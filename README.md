# Retail sentiment and next-day price outlook for HKEX and KRX

A Python pipeline that reads what retail investors say about ten stocks, adds recent news, scores the tone,
lines it up with price bars, predicts the next trading day's close (n+1), and tests that prediction on data
the model never trained on. It ends in a single visual report.

Built for the CrowdWisdomTrading AI agents developer assessment.

![Report preview](docs/report_preview.png)

The preview above is generated from **synthetic demo data** (see "Demo mode"). Open
[`docs/sample_report_demo.html`](docs/sample_report_demo.html) in a browser to explore it.

## What it does

| Step | What happens | Code |
|---|---|---|
| 1. Social ingestion | Apify actors scrape the last 10 days of posts for 5 stocks on each exchange, 2 sources per exchange | `src/sentpipe/apify_sources.py` |
| 2. News | Exa searches recent news per stock | `src/sentpipe/exa_news.py` |
| 3. Prices | Daily OHLCV bars through yfinance | `src/sentpipe/prices.py` |
| 4. Sentiment | Multilingual scoring (English, Korean, Chinese), lexicon baseline or an LLM | `src/sentpipe/sentiment.py` |
| 5. Alignment | UTC timestamps mapped to exchange-local trading bars with no look-ahead | `src/sentpipe/features.py` |
| 6. Extraction | Per ticker: price, sentiment, direction, position, support and resistance, extra signals | `src/sentpipe/signals.py`, `levels.py` |
| 7. Prediction | Next-day return model with walk-forward validation against baselines | `src/sentpipe/model.py` |
| 8. Report | Ranked tables per exchange, level ladders, out-of-sample results | `src/sentpipe/report.py` |

```mermaid
flowchart LR
  A[Apify actors<br/>LIHKG, Naver, Telegram] --> D[Unified post table<br/>UTC, text, engagement, followers]
  B[Exa news search] --> N[News table]
  P[yfinance daily bars] --> F
  D --> S[Sentiment scoring]
  N --> S
  S --> F[Bar alignment and features]
  F --> M[Walk-forward model]
  F --> G[Signals and S/R levels]
  M --> G
  G --> R[HTML report and CSV/JSON]
  M --> R
```

## Universe and sources

| Exchange | Assets | Social sources (2 per exchange) |
|---|---|---|
| HKEX | Tencent 0700, Alibaba 9988, Xiaomi 1810, Meituan 3690, HSBC 0005 | LIHKG, Telegram channels |
| KRX | Samsung Electronics 005930, SK hynix 000660, NAVER 035420, Kakao 035720, LG Energy Solution 373220 | Naver Finance discussion boards, Telegram channels |

Change any of it in `config.yaml`.

### Apify actors used

| Source | Actor ID | Input used |
|---|---|---|
| Naver Finance boards | `hgservices/naver-stock-discussion-scraper` | `stocks`, `dateFrom`, `maxResults` |
| LIHKG | `claude_code_reviewer/lihkg-scraper` | `mode: search`, `keywords`, `maxItems`, `dateFrom` |
| Telegram | `automation-lab/telegram-scraper` | `channels`, `maxMessages`, `lastNDays`, `keywords` |

News comes from the Exa search API (`POST https://api.exa.ai/search`, `category: news`).

## Quick start

```bash
git clone <this repo> && cd hengseng-sentiment-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. No keys needed: run everything on synthetic data
python run_pipeline.py --demo                          # writes outputs/report.html

# 2. Live run
cp .env.example .env                                   # add APIFY_TOKEN and EXA_API_KEY
# add at least one public channel under telegram_channels for each exchange in config.yaml
python run_pipeline.py                                 # scrape, score, predict, report
python run_pipeline.py --skip-scrape                   # rebuild from cached Apify output, spends no credits

# 3. Next trading day: check yesterday's forecasts against what happened
python run_pipeline.py --score                         # writes outputs/forecast_scored.csv
```

Outputs land in `outputs/`: `report.html`, `ticker_summary.csv/json`, `posts.csv`, `news.csv`,
`panel.csv`, `walk_forward_predictions.csv`, `backtest_summary.csv`, and an append-only `forecast_log.csv`.
Raw actor output is saved to `data/raw/` so every run can be reproduced or replayed.

## Method

**Alignment without look-ahead.** Each post is converted to UTC, then to the exchange's local date, and assigned to
the last trading bar on or before that date. Weekend and after-close posts therefore attach to the preceding bar and
are only used to predict the bar that follows. A unit test mutates future posts and checks that earlier feature rows do
not change.

**Features.** Price: 1 and 3 day return, 5 day volatility, daily range, volume vs 20 day average. Social: engagement and
author weighted sentiment, day-on-day change, share of bullish posts, mention surge against the stock's own earlier days.
News: mean sentiment and article count. Engagement weight uses likes, replies and views; author weight uses follower
count where the source provides one (Telegram subscribers) and a neutral weight otherwise; Naver verified holders get a
small boost.

**Target.** `close[t+1] / close[t] - 1`, converted back to a price forecast for n+1.

**Validation.** Expanding-window walk-forward. For test day *d* the model trains only on rows dated before *d*.
Four models are scored on identical rows: no change (naive), mean return, price features only, and price plus sentiment.
Reported: average miss, RMSE, direction accuracy with a 95% Wilson interval, and skill against the naive baseline.
Ridge regression with heavy shrinkage (`ridge_alpha: 30`) is used because there are tens of training rows and a dozen features.

**Extra signals (the creative part).**
- Crowd positioning: counts of authors who state they are long or short, and the share of posts from verified holders.
- Conviction: how many of social, news and model forecast agree with the call (0 to 3).
- Divergence notes: crowd bullish into a falling price, or bearish into a rising price (squeeze watch).
- Hype ratio: latest day's mentions against the earlier daily average.
- Support and resistance ladder: clustered swing highs and lows over 120 bars, with touch counts and pivots as a fallback.
- Position: Long or Short only when crowd direction and model forecast agree, otherwise Flat. Not investment advice.

## Honest limitations

- **Small sample.** Ten days is about seven trading bars per stock. The walk-forward test has a few dozen predictions,
  which cannot establish an edge. The report says so next to the numbers instead of hiding it. The correct reading of a
  result near the naive baseline is "no measurable signal yet", not "the model works".
- **Sentiment engine.** The default is a transparent multilingual word list. It misses sarcasm and slang. Set
  `sentiment.engine: llm` and `ANTHROPIC_API_KEY` to use an LLM scorer, which falls back to the word list on any error.
- **Follower counts.** Only Telegram exposes subscriber counts. Naver and LIHKG do not, so those posts get a neutral author weight.
- **Actor output formats.** Naver and Telegram field names follow each actor's published documentation. The LIHKG search
  output schema was not documented in full, so its adapter reads several candidate field names. On your first live run,
  open `data/raw/HKEX_lihkg.json` and confirm posts map correctly (`tests/test_core.py` shows the expected shape).
- **Demo mode.** Synthetic crowd sentiment is generated from the same day's return, as real crowds react to price. It carries
  no information about the next day, so a sound model should show no skill there, and it does not.

## Project layout

```
config.yaml            exchanges, assets, aliases, actors, limits, model settings
run_pipeline.py        CLI entry point (--demo, --skip-scrape, --score)
src/sentpipe/          schema, apify_sources, exa_news, prices, sentiment, features, levels, signals, model, report, demo
tests/test_core.py     lexicon, matching, alignment, normalisers, levels, walk-forward leakage checks
docs/                  sample report and preview images
SUBMISSION.md          what to email and the actor IDs
```

Run the tests with `python -m pytest -q`.

## Security

Tokens live in `.env`, which is git-ignored. Do not commit them. Share them only in the submission email, using keys created
for this assessment, and revoke them after review.
