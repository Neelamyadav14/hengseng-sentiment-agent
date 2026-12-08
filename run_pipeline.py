#!/usr/bin/env python3
"""End-to-end pipeline: scrape -> news -> score -> align -> predict n+1 -> report.

Examples
  python run_pipeline.py --demo            no keys needed, synthetic data, produces a sample report
  python run_pipeline.py                   live run (needs APIFY_TOKEN and EXA_API_KEY in .env)
  python run_pipeline.py --skip-scrape     rebuild from cached Apify output in data/raw (no credits spent)
  python run_pipeline.py --score           check earlier forecasts against what the market actually did
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from sentpipe.features import build_panel  # noqa: E402
from sentpipe.model import forecast_next, score_forecast_log, summarise, walk_forward  # noqa: E402
from sentpipe.report import render_report  # noqa: E402
from sentpipe.schema import iter_assets  # noqa: E402
from sentpipe.sentiment import add_sentiment  # noqa: E402
from sentpipe.signals import build_signals  # noqa: E402

log = logging.getLogger("pipeline")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--demo", action="store_true", help="use synthetic data, no API keys needed")
    ap.add_argument("--skip-scrape", action="store_true", help="reuse cached Apify output from data/raw")
    ap.add_argument("--score", action="store_true", help="score the forecast log against realised prices")
    return ap.parse_args()


def need(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        sys.exit(f"Missing {name}. Copy .env.example to .env and fill it in, or run with --demo.")
    return v


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC")
    today = now.tz_localize(None)
    assets = iter_assets(cfg)

    if args.score:
        from sentpipe.prices import fetch_prices

        p = out / "forecast_log.csv"
        if not p.exists():
            sys.exit("No forecast_log.csv yet. Run the pipeline first, then score after the next trading day closes.")
        fl = pd.read_csv(p)
        scored = score_forecast_log(fl, fetch_prices([a for a in assets if a["ticker"] in set(fl["ticker"])], 30))
        scored.to_csv(out / "forecast_scored.csv", index=False)
        done = scored.dropna(subset=["actual_price"])
        log.info("Scored %d of %d forecasts. Mean absolute error %.2f%%, direction right %.0f%%",
                 len(done), len(scored), done["error_pct"].abs().mean() if len(done) else float("nan"),
                 100 * done["direction_ok"].mean() if len(done) else float("nan"))
        return

    # ---------------------------------------------------------------- data
    if args.demo:
        from sentpipe import demo

        prices = demo.demo_prices(assets, today)
        sources = {ex: v["sources"] for ex, v in cfg["exchanges"].items()}
        posts = demo.demo_posts(assets, sources, prices, today, cfg["lookback_days"])
        news = demo.demo_news(assets, today)
    else:
        from sentpipe.apify_sources import ApifyRunner, fetch_exchange_posts
        from sentpipe.exa_news import fetch_news
        from sentpipe.prices import fetch_prices

        raw_dir = ROOT / "data" / "raw"
        runner = None if args.skip_scrape else ApifyRunner(need("APIFY_TOKEN"), raw_dir)
        prices = fetch_prices(assets, cfg["price_history_days"])
        posts = pd.concat([fetch_exchange_posts(cfg, ex, runner, raw_dir, replay=args.skip_scrape)
                           for ex in cfg["exchanges"]], ignore_index=True)
        news = fetch_news(need("EXA_API_KEY"), assets, cfg) if not args.skip_scrape else pd.read_csv(
            out / "news.csv", parse_dates=["ts_utc"]).assign() if (out / "news.csv").exists() else pd.DataFrame()
        if posts.empty:
            sys.exit("No posts were collected. Check data/raw/*.json and the Apify run logs.")
        if "ts_utc" in news and len(news):
            news["ts_utc"] = pd.to_datetime(news["ts_utc"], utc=True)

    sources_used = posts.groupby("exchange")["source"].unique().apply(list).to_dict()
    for ex in cfg["exchanges"]:
        if len(sources_used.get(ex, [])) < 2:
            log.warning("%s has %d social source(s); the assignment requires at least 2.", ex, len(sources_used.get(ex, [])))

    # ---------------------------------------------------------------- score, align, model
    posts = add_sentiment(posts, cfg)
    if len(news):
        news["doc"] = (news["title"].fillna("") + ". " + news["text"].fillna("")).str.strip()
        news = add_sentiment(news, cfg, text_col="doc").drop(columns=["doc"])
    else:
        news = pd.DataFrame(columns=["exchange", "ticker", "title", "url", "ts_utc", "text", "source_domain", "sentiment"])

    panel = build_panel(assets, prices, posts, news, cfg["lookback_days"], today)
    if panel.empty:
        sys.exit("No overlap between price bars and the social window.")
    wf = walk_forward(panel, cfg["min_train_dates"], cfg["ridge_alpha"])
    summary = summarise(wf)
    fc = forecast_next(panel, cfg["ridge_alpha"])
    sig = build_signals(assets, prices, posts, news, fc, cfg, now)

    # ---------------------------------------------------------------- outputs
    posts.to_csv(out / "posts.csv", index=False)
    news.to_csv(out / "news.csv", index=False)
    panel.to_csv(out / "panel.csv", index=False)
    wf.to_csv(out / "walk_forward_predictions.csv", index=False)
    summary.to_csv(out / "backtest_summary.csv", index=False)
    sig.drop(columns=["mentions_by_source"]).to_csv(out / "ticker_summary.csv", index=False)
    (out / "ticker_summary.json").write_text(sig.to_json(orient="records", force_ascii=False, indent=1), encoding="utf-8")
    html = render_report(sig, wf, summary, cfg, now, args.demo, sources_used)
    (out / "report.html").write_text(html, encoding="utf-8")

    if not args.demo:
        fl = fc.rename(columns={"date": "base_date", "close": "base_close"})[["exchange", "ticker", "base_date", "base_close", "pred_price"]]
        fl.insert(0, "run_utc", now.isoformat())
        p = out / "forecast_log.csv"
        fl.to_csv(p, mode="a", header=not p.exists(), index=False)

    log.info("Done. Report: %s", out / "report.html")
    if len(summary):
        print(summary[summary["scope"] == "ALL"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
