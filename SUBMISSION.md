# Submission checklist

Email to: gilad@crowdwisdomtrading.com

1. Link to this repository (GitHub or GitLab).
2. APIFY token and EXA API key, plus the actor IDs below. Create a fresh token for this, and revoke it after they have reviewed it.

## Actor IDs

| Source | Actor |
|---|---|
| Naver Finance discussion boards (KRX) | `hgservices/naver-stock-discussion-scraper` |
| LIHKG (HKEX) | `claude_code_reviewer/lihkg-scraper` |
| Telegram (HKEX and KRX) | `automation-lab/telegram-scraper` |

Exa endpoint: `POST https://api.exa.ai/search` (category `news`).

## Email template

Subject: Sentiment price prediction assessment, [Your name]

Hi Gilad,

Here is my submission for the AI agents developer assessment.

Repository: <link>

Pipeline reproduction
- Apify actors: hgservices/naver-stock-discussion-scraper, claude_code_reviewer/lihkg-scraper, automation-lab/telegram-scraper
- APIFY_TOKEN: <token>
- EXA_API_KEY: <key>
- Run: `pip install -r requirements.txt`, copy `.env.example` to `.env`, then `python run_pipeline.py`. `python run_pipeline.py --demo` runs without keys.

What is in the repo: scraping for 5 stocks per exchange from 2 sources each, Exa news, UTC-aligned features, a walk-forward n+1 model
compared with naive baselines, per-ticker levels and signals, and a visual report. The README lists limitations plainly.

Thanks for the opportunity,
[Your name]

## Before sending

- [ ] Fill telegram_channels for HKEX and KRX in config.yaml (public channels only)
- [ ] Run live once and open outputs/report.html
- [ ] Confirm data/raw/HKEX_lihkg.json fields map to posts (see README, limitations)
- [ ] Replace docs/sample_report_demo.html and docs/report_preview.png with a screenshot of your live report
- [ ] Commit, push, confirm .env is not in the repository
