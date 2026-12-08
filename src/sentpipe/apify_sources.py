"""Social data from Apify actors, normalised into one post schema.

Each source has two parts:
  fetch_*      calls the actor and caches the raw JSON under data/raw/
  normalize_*  a pure function turning raw rows into the unified schema (unit-testable,
               and reused by --skip-scrape to replay cached runs without spending credits)
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .schema import finalize_posts, match_assets, pick, to_num, to_utc

log = logging.getLogger(__name__)

# ---------------------------------------------------------------- runner

class ApifyRunner:
    def __init__(self, token: str, raw_dir: Path):
        from apify_client import ApifyClient  # lazy: demo mode needs no Apify install

        self.client = ApifyClient(token)
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def run(self, actor_id: str, run_input: dict, cache_name: str) -> list[dict]:
        """Run an actor and wait for it. Written to work with apify-client 1.x, 2.x and 3.x, whose
        run options and return types differ (dict in 1.x, a Run object later)."""
        log.info("Apify run: %s (%s)", actor_id, cache_name)
        run = self.client.actor(actor_id).call(run_input=run_input)
        if run is None:
            raise RuntimeError(f"Apify returned no run for {actor_id}; check your token and the actor page.")
        dataset_id = _run_field(run, "default_dataset_id", "defaultDatasetId")
        run_id = _run_field(run, "id", "id")
        items = list(self.client.dataset(dataset_id).iterate_items())
        (self.raw_dir / f"{cache_name}.json").write_text(
            json.dumps({"actor": actor_id, "input": run_input, "run_id": str(run_id), "items": items},
                       ensure_ascii=False, indent=1, default=str),
            encoding="utf-8",
        )
        log.info("  -> %d rows", len(items))
        return items


def _run_field(run, attr: str, key: str):
    """Read a field from either a dict (old client) or an object (new client)."""
    if isinstance(run, dict):
        return run.get(key)
    return getattr(run, attr, None)


def load_cached(raw_dir: Path, cache_name: str) -> list[dict]:
    p = Path(raw_dir) / f"{cache_name}.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8")).get("items", [])

# ---------------------------------------------------------------- Naver Finance discussion boards

def naver_input(assets: list[dict], days: int, max_posts: int) -> dict:
    date_from = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    return {"stocks": [a["code"] for a in assets], "dateFrom": date_from, "maxResults": max_posts}


def normalize_naver(items: list[dict], assets: list[dict], exchange: str) -> pd.DataFrame:
    by_code = {a["code"]: a for a in assets}
    rows = []
    for it in items:
        if it.get("type", "post") != "post" or it.get("postType") == "itemNewsPrice":
            continue  # skip notices and Naver's automatic price-move alerts
        asset = by_code.get(str(it.get("stockCode", "")))
        if asset is None:
            continue
        text = " ".join(x for x in [it.get("title"), it.get("text")] if x)
        rows.append({
            "exchange": exchange, "ticker": asset["ticker"], "source": "naver",
            "post_id": it.get("postId"), "ts_utc": to_utc(it.get("writtenAt")), "text": text,
            "likes": to_num(it.get("likes")), "reposts": 0.0,  # Naver has no repost concept
            "views": to_num(it.get("views")), "author": it.get("author"),
            "followers": None,  # Naver does not expose follower counts
            "is_holder": bool(it.get("isHolderVerified", False)),
        })
    return finalize_posts(rows)

# ---------------------------------------------------------------- LIHKG (keyword search mode)

def lihkg_input(assets: list[dict], days: int, max_items: int) -> dict:
    """Search every name a Hong Kong user might type. Short digit codes are kept only at 4 digits."""
    keywords: list[str] = []
    for a in assets:
        for al in a["aliases"]:
            if al.isdigit() and len(al) != 4:
                continue
            if al not in keywords:
                keywords.append(al)
    return {
        "mode": "search", "keywords": keywords[:50], "maxItems": max_items,
        "order": "desc_reply_time", "dateFrom": f"{days}d",
        "proxyConfiguration": {"useApifyProxy": True},
    }


def normalize_lihkg(items: list[dict], assets: list[dict], exchange: str) -> pd.DataFrame:
    rows = []
    for it in items:
        title = pick(it, ["title", "thread_title"], "")
        body = pick(it, ["content", "text", "body", "message"], "")
        text = f"{title} {body}".strip()
        # last_reply_at = when the thread was active; created_at can be weeks older than the window.
        ts = to_utc(pick(it, ["last_reply_at", "last_reply_time", "reply_time", "created_at", "create_time",
                              "createTime", "createdAt", "time", "date", "dateTime"]))
        # Prefer matching on the text; fall back to the search keyword that produced the row.
        hits = match_assets(f"{text} {pick(it, ['source_query', 'keyword', 'searchKeyword', 'query'], '')}", assets)
        for a in hits:
            rows.append({
                "exchange": exchange, "ticker": a["ticker"], "source": "lihkg",
                "post_id": pick(it, ["thread_id", "id", "threadId", "post_id", "thread_url", "url"], hash(text)),
                "ts_utc": ts, "text": text,
                "likes": to_num(pick(it, ["like_count", "likeCount", "likes", "upvotes", "like"])),
                "reposts": to_num(pick(it, ["no_of_reply", "reply_count", "replyCount", "replies"])),
                "views": to_num(pick(it, ["views", "view_count", "viewCount"])),
                "author": pick(it, ["user_nickname", "nickname", "author", "username", "user"]),
                "followers": None,  # LIHKG exposes no follower graph
                "is_holder": False,
            })
    return finalize_posts(rows)

# ---------------------------------------------------------------- Telegram public channels

def telegram_input(assets: list[dict], channels: list[str], days: int, max_messages: int) -> dict:
    keywords = sorted({al for a in assets for al in a["aliases"] if not al.isdigit()})
    return {"channels": channels, "maxMessages": max_messages, "lastNDays": days,
            "keywords": keywords, "includeChannelInfo": True}


def normalize_telegram(items: list[dict], assets: list[dict], exchange: str) -> pd.DataFrame:
    subs = {}
    for it in items:
        if it.get("rowType") == "profile" or ("subscribers" in it and "messageId" not in it):
            name = str(pick(it, ["channelUsername", "username", "channel"], "")).lower()
            subs[name] = to_num(it.get("subscribers"), default=0) or None
    rows = []
    for it in items:
        if it.get("rowType", "message") != "message" or not it.get("text"):
            continue
        chan = str(it.get("channelUsername", "")).lower()
        for a in match_assets(it["text"], assets):
            rows.append({
                "exchange": exchange, "ticker": a["ticker"], "source": "telegram",
                "post_id": f"{chan}/{it.get('messageId')}", "ts_utc": to_utc(it.get("date")),
                "text": it["text"], "likes": to_num(it.get("totalReactions")), "reposts": 0.0,
                "views": to_num(it.get("views")), "author": it.get("channelTitle") or chan,
                "followers": subs.get(chan), "is_holder": False,
            })
    return finalize_posts(rows)

# ---------------------------------------------------------------- orchestration

def fetch_exchange_posts(cfg: dict, exchange: str, runner: ApifyRunner | None, raw_dir: Path,
                         replay: bool = False) -> pd.DataFrame:
    ex = cfg["exchanges"][exchange]
    assets = [{**a, "exchange": exchange} for a in ex["assets"]]
    days, lim = cfg["lookback_days"], cfg["limits"]
    frames = []
    for src in ex["sources"]:
        name = f"{exchange}_{src}"
        if src == "naver":
            fn_in = lambda: naver_input(assets, days, lim["naver_max_posts_per_stock"])  # noqa: E731
            norm = normalize_naver
        elif src == "lihkg":
            fn_in = lambda: lihkg_input(assets, days, lim["lihkg_max_items_per_keyword"])  # noqa: E731
            norm = normalize_lihkg
        elif src == "telegram":
            channels = ex.get("telegram_channels") or []
            if not channels and not replay:
                log.warning("%s: no telegram_channels in config.yaml, skipping Telegram. "
                            "The assignment needs 2 sources per exchange.", exchange)
                continue
            fn_in = lambda: telegram_input(assets, channels, days, lim["telegram_max_messages_per_channel"])  # noqa: E731
            norm = normalize_telegram
        else:
            log.warning("unknown source %s", src)
            continue
        items = load_cached(raw_dir, name) if replay else runner.run(cfg["actors"][src], fn_in(), name)
        frames.append(norm(items, assets, exchange))
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else finalize_posts([])
