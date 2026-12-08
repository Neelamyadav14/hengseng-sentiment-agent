"""Self-contained HTML report (inline CSS, inline SVG, a few lines of JS for column sorting)."""
from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd

MODEL_LABEL = {"naive": "No change (naive)", "drift": "Mean return", "price_only": "Price features only",
               "price_social": "Price plus sentiment"}

CSS = """
:root{--ink:#0B3532;--teal:#0F766E;--teal-d:#0B4F4A;--sea:#D5EBE8;--mist:#F2F8F7;--rust:#B5472E;--slate:#5B6F6D;--line:#CFE0DD;--paper:#fff}
*{box-sizing:border-box}
body{margin:0;background:var(--mist);color:var(--ink);font:15px/1.55 "Segoe UI",system-ui,-apple-system,sans-serif}
.wrap{max-width:1120px;margin:0 auto;padding:40px 24px 72px}
h1,h2,h3{font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;font-weight:600;color:var(--teal-d);margin:0}
h1{font-size:34px;line-height:1.15;letter-spacing:-.01em}
h2{font-size:24px;margin-bottom:6px}
h3{font-size:17px}
.lede{max-width:70ch;color:var(--slate);margin:10px 0 0}
.banner{background:#FFF4E5;border:1px solid #E8B96A;color:#6B4A0F;padding:10px 14px;border-radius:6px;margin:20px 0 0;max-width:80ch}
section{margin-top:48px}
.sub{color:var(--slate);margin:0 0 16px;max-width:80ch}
table{width:100%;border-collapse:collapse;background:var(--paper);border:1px solid var(--line)}
th,td{padding:10px 12px;text-align:left;border-bottom:1px solid var(--line);vertical-align:middle;white-space:nowrap}
th{font-weight:600;font-size:13px;color:var(--slate);background:var(--paper);white-space:normal}
th.sort{cursor:pointer;color:var(--teal)}
th.sort:hover{text-decoration:underline}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.tick{font-weight:600}
.nm{color:var(--slate);font-size:13px;display:block}
.scroll{overflow-x:auto;border:1px solid var(--line);background:var(--paper)}
.scroll table{border:0}
.chip{display:inline-block;padding:2px 10px;border-radius:99px;font-size:13px;font-weight:600}
.bullish{background:var(--sea);color:var(--teal-d)}
.bearish{background:#F6DDD5;color:#7C2D18}
.neutral{background:#E9EFEE;color:var(--slate)}
.pos{color:var(--teal)} .neg{color:var(--rust)}
details{background:var(--paper);border:1px solid var(--line);border-top:0;padding:10px 14px}
details:first-of-type{border-top:1px solid var(--line)}
summary{cursor:pointer;font-weight:600}
details p{margin:8px 0 0;max-width:90ch}
.muted{color:var(--slate)}
.grid{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:28px;align-items:start}
@media(max-width:900px){.grid{grid-template-columns:1fr}}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:13px;color:var(--slate);margin:10px 0 0}
.legend i{display:inline-block;width:10px;height:10px;margin-right:6px;vertical-align:-1px}
footer{margin-top:56px;color:var(--slate);font-size:13px;max-width:90ch}
@media print{body{background:#fff}.wrap{padding:0}details{break-inside:avoid}}
"""

JS = """
document.querySelectorAll('table[data-sortable]').forEach(function(t){
  t.querySelectorAll('th.sort').forEach(function(th){
    th.addEventListener('click',function(){
      var key=th.dataset.key,body=t.tBodies[0],rows=Array.from(body.rows);
      var dir=th.dataset.dir==='desc'?'asc':'desc';
      t.querySelectorAll('th.sort').forEach(function(x){delete x.dataset.dir});
      th.dataset.dir=dir;
      rows.sort(function(a,b){var x=parseFloat(a.dataset[key]),y=parseFloat(b.dataset[key]);return dir==='desc'?y-x:x-y});
      rows.forEach(function(r,i){body.appendChild(r);r.querySelector('.rk').textContent=i+1});
    });
  });
});
"""


def _fmt_price(v: float, cur: str) -> str:
    return f"{v:,.0f}" if v >= 1000 else f"{v:,.2f}"


def _pct(v: float, signed: bool = True) -> str:
    return f"{v * 100:+.2f}%" if signed else f"{v * 100:.1f}%"


def sentiment_bar(score: float) -> str:
    w, half = 120, 60
    L = min(abs(score) * 2.5, 1) * half
    colour = "#0F766E" if score >= 0 else "#B5472E"
    x = half if score >= 0 else half - L
    return (f'<svg width="{w}" height="14" role="img" aria-label="sentiment {score:+.2f}">'
            f'<rect x="0" y="5" width="{w}" height="4" fill="#E3EEEC"/>'
            f'<rect x="{x:.1f}" y="2" width="{L:.1f}" height="10" fill="{colour}"/>'
            f'<line x1="{half}" y1="0" x2="{half}" y2="14" stroke="#0B3532" stroke-width="1"/></svg>')


def ladder(r: pd.Series) -> str:
    """Support/resistance ladder with today's price (dot) and the n+1 forecast (diamond)."""
    lo = min(r["s2"], r["pred_price"], r["price"]) * 0.998
    hi = max(r["r2"], r["pred_price"], r["price"]) * 1.002
    W, H = 190, 26

    def x(v):
        return 6 + (v - lo) / (hi - lo) * (W - 12)

    def tick(v, c, h, tip):
        return f'<line x1="{x(v):.1f}" y1="{13 - h}" x2="{x(v):.1f}" y2="{13 + h}" stroke="{c}" stroke-width="2"><title>{tip}</title></line>'

    d = x(r["pred_price"])
    return (f'<svg width="{W}" height="{H}" role="img" aria-label="price between support and resistance">'
            f'<line x1="6" y1="13" x2="{W - 6}" y2="13" stroke="#CFE0DD" stroke-width="2"/>'
            + tick(r["s2"], "#9CC5C0", 4, f"Support 2: {r['s2']:,.2f}") + tick(r["r2"], "#9CC5C0", 4, f"Resistance 2: {r['r2']:,.2f}")
            + tick(r["s1"], "#0F766E", 7, f"Support 1: {r['s1']:,.2f}") + tick(r["r1"], "#B5472E", 7, f"Resistance 1: {r['r1']:,.2f}")
            + f'<circle cx="{x(r["price"]):.1f}" cy="13" r="5" fill="#0B3532"><title>Current price</title></circle>'
            f'<path d="M{d:.1f} 6 L{d + 5:.1f} 13 L{d:.1f} 20 L{d - 5:.1f} 13 Z" fill="#fff" stroke="#0B3532" stroke-width="1.5">'
            f'<title>Forecast for next day: {r["pred_price"]:,.2f}</title></path></svg>')


def exchange_section(ex: str, sig: pd.DataFrame, sources: list[str]) -> str:
    d = sig[sig["exchange"] == ex].sort_values("mentions", ascending=False).reset_index(drop=True)
    cur = d["currency"].iloc[0]
    rows, details = [], []
    for i, r in d.iterrows():
        src = ", ".join(f"{k} {v}" for k, v in r["mentions_by_source"].items()) or "none"
        pos_cls = {"Long": "pos", "Short": "neg", "Flat": "muted"}[r["position"]]
        rows.append(
            f'<tr data-mentions="{r["mentions"]}" data-sent="{r["combined_score"]:.4f}">'
            f'<td class="num rk">{i + 1}</td>'
            f'<td><span class="tick">{html.escape(r["ticker"])}</span><span class="nm">{html.escape(r["name"])}</span></td>'
            f'<td class="num">{_fmt_price(r["price"], cur)}<span class="nm">{_pct(r["ret_1d"])} day</span></td>'
            f'<td class="num">{r["mentions"]:,}<span class="nm">{r["news_n"]} news</span></td>'
            f'<td>{sentiment_bar(r["combined_score"])}<span class="nm">{r["combined_score"]:+.2f}</span></td>'
            f'<td><span class="chip {r["direction"]}">{r["direction"].capitalize()}</span></td>'
            f'<td class="{pos_cls}"><b>{r["position"]}</b><span class="nm">{r["conviction"]} of 3 signals agree</span></td>'
            f'<td>{ladder(r)}</td>'
            f'<td class="num">{_fmt_price(r["pred_price"], cur)}<span class="nm {"pos" if r["pred_ret"] >= 0 else "neg"}">{_pct(r["pred_ret"])}</span></td>'
            f'</tr>')
        bits = [f"Sources: {src}. Bullish posts {r['bull_share']:.0%}, bearish posts {r['bear_share']:.0%}."]
        if r["holder_share"] > 0:
            bits.append(f"Verified holders wrote {r['holder_share']:.0%} of posts.")
        if r["self_reported_long"] or r["self_reported_short"]:
            bits.append(f"Authors stating a position: {r['self_reported_long']} long, {r['self_reported_short']} short.")
        bits.append(f"Support {r['s1']:,.2f} ({int(r['s1_touches'])} touches) and {r['s2']:,.2f}; resistance {r['r1']:,.2f} ({int(r['r1_touches'])} touches) and {r['r2']:,.2f}.")
        extra = ""
        if r["note"]:
            extra += f'<p><b>Worth a look:</b> {html.escape(r["note"])}.</p>'
        if r["top_post"]:
            extra += f'<p class="muted">Most engaged post ({html.escape(r["top_post_source"])}): {html.escape(r["top_post"])}</p>'
        if r["top_headline"]:
            extra += f'<p class="muted">Latest headline: {html.escape(r["top_headline"])}</p>'
        details.append(f'<details><summary>{html.escape(r["ticker"])}  {html.escape(r["name"])}</summary><p>{" ".join(bits)}</p>{extra}</details>')
    head = ('<tr><th class="num">#</th><th>Asset</th><th class="num">Price</th>'
            '<th class="num sort" data-key="mentions" title="Sort by mentions">Mentions</th>'
            '<th class="sort" data-key="sent" title="Sort by sentiment score">Sentiment</th>'
            '<th>Direction</th><th>Position</th><th>Support and resistance</th><th class="num">Next day</th></tr>')
    return (f'<section><h2>{ex}</h2><p class="sub">Ranked by social mentions in the last 10 days. Sources: {html.escape(", ".join(sources))}, plus Exa news. '
            f'Click Mentions or Sentiment to re-sort. Prices in {cur}.</p>'
            f'<div class="scroll"><table data-sortable><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'
            f'<div class="legend"><span><i style="background:#0B3532;border-radius:50%"></i>Current price</span>'
            f'<span><i style="background:#fff;border:1.5px solid #0B3532;transform:rotate(45deg)"></i>Next day forecast</span>'
            f'<span><i style="background:#0F766E"></i>Nearest support</span><span><i style="background:#B5472E"></i>Nearest resistance</span></div>'
            f'<div style="margin-top:14px">{"".join(details)}</div></section>')


def scatter(wf: pd.DataFrame) -> str:
    d = wf[wf["model"] == "price_social"]
    if d.empty:
        return '<p class="muted">Not enough dates for a walk-forward test.</p>'
    W, H, pad = 380, 300, 40
    m = max(float(d["target_ret"].abs().max()), float(d["pred_ret"].abs().max()), 0.01) * 1.15 * 100

    def X(v):
        return pad + (v * 100 + m) / (2 * m) * (W - pad - 10)

    def Y(v):
        return H - pad - (v * 100 + m) / (2 * m) * (H - pad - 10)

    pts = "".join(f'<circle cx="{X(r.pred_ret):.1f}" cy="{Y(r.target_ret):.1f}" r="4" '
                  f'fill="{"#0F766E" if r.exchange == "HKEX" else "#B5472E"}" fill-opacity=".75"><title>{r.ticker} {r.date:%Y-%m-%d}: predicted {r.pred_ret*100:+.2f}%, actual {r.target_ret*100:+.2f}%</title></circle>'
                  for r in d.itertuples())
    return (f'<svg width="{W}" height="{H}" role="img" aria-label="predicted versus actual next-day return">'
            f'<rect x="{pad}" y="10" width="{W - pad - 10}" height="{H - pad - 10}" fill="#fff" stroke="#CFE0DD"/>'
            f'<line x1="{X(0):.1f}" y1="10" x2="{X(0):.1f}" y2="{H - pad}" stroke="#CFE0DD"/>'
            f'<line x1="{pad}" y1="{Y(0):.1f}" x2="{W - 10}" y2="{Y(0):.1f}" stroke="#CFE0DD"/>'
            f'<line x1="{X(-m/100):.1f}" y1="{Y(-m/100):.1f}" x2="{X(m/100):.1f}" y2="{Y(m/100):.1f}" stroke="#0B3532" stroke-dasharray="4 4"/>'
            f'{pts}<text x="{W/2:.0f}" y="{H - 8}" text-anchor="middle" font-size="12" fill="#5B6F6D">Predicted next-day return (%)</text>'
            f'<text x="12" y="{H/2:.0f}" font-size="12" fill="#5B6F6D" transform="rotate(-90 12 {H/2:.0f})" text-anchor="middle">Actual (%)</text>'
            f'<text x="{pad}" y="{H - 24}" font-size="11" fill="#5B6F6D">{-m:.1f}</text><text x="{W - 30}" y="{H - 24}" font-size="11" fill="#5B6F6D">{m:.1f}</text></svg>'
            f'<div class="legend"><span><i style="background:#0F766E;border-radius:50%"></i>HKEX</span>'
            f'<span><i style="background:#B5472E;border-radius:50%"></i>KRX</span><span>Dashed line: perfect forecast</span></div>')


def backtest_section(summary: pd.DataFrame, wf: pd.DataFrame) -> str:
    if summary.empty:
        return "<section><h2>Out-of-sample check</h2><p class='sub'>Not enough dates to run the walk-forward test.</p></section>"
    s = summary[summary["scope"] == "ALL"].set_index("model")
    verdict = ""
    if "price_social" in s.index:
        sk = s.loc["price_social", "skill_vs_naive"]
        if sk > 0.05:
            verdict = f"On these test rows the price-plus-sentiment model misses by {abs(sk):.0%} less than the no-change baseline."
        elif sk < -0.05:
            verdict = f"On these test rows the price-plus-sentiment model misses by {abs(sk):.0%} more than the no-change baseline, so it adds no value yet."
        else:
            verdict = "On these test rows the model is level with the no-change baseline, so it adds no measurable value yet."
        n = int(s.loc["price_social", "n"])
        verdict += f" The test has only {n} predictions, so treat this as a working proof of the pipeline rather than evidence of an edge."
    body = []
    for m in ["naive", "drift", "price_only", "price_social"]:
        if m not in s.index:
            continue
        r = s.loc[m]
        dir_cell = (f'<td class="num">{r["direction_acc"]:.0%}<span class="nm">{r["dir_ci_low"]:.0%} to {r["dir_ci_high"]:.0%}</span></td>'
                    if pd.notna(r["direction_acc"]) else '<td class="num muted">not applicable</td>')
        body.append(f'<tr><td>{MODEL_LABEL[m]}</td><td class="num">{int(r["n"])}</td><td class="num">{r["mae_pct"]:.2f}%</td>'
                    f'<td class="num">{r["rmse_pct"]:.2f}%</td>{dir_cell}'
                    f'<td class="num">{r["skill_vs_naive"]:+.0%}</td></tr>')
    return (f'<section><h2>Out-of-sample check</h2>'
            f'<p class="sub">Walk-forward test: for each test day the model is trained only on earlier days, then asked for that day\'s close-to-next-close move. {html.escape(verdict)}</p>'
            f'<div class="grid"><div class="scroll"><table><thead><tr><th>Model</th><th class="num">Test rows</th><th class="num">Average miss</th>'
            f'<th class="num">Typical miss</th><th class="num">Direction right</th><th class="num">Vs no change</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div><div>{scatter(wf)}</div></div></section>')


def render_report(sig: pd.DataFrame, wf: pd.DataFrame, summary: pd.DataFrame, cfg: dict,
                  run_time: pd.Timestamp, demo: bool, sources_used: dict[str, list[str]]) -> str:
    banner = ('<div class="banner"><b>Demo data.</b> Prices, posts and news on this page are synthetic and were generated to test the pipeline. '
              'Nothing here describes real markets.</div>') if demo else ""
    summaries = []
    for ex in cfg["exchanges"]:
        d = sig[sig["exchange"] == ex]
        if d.empty:
            continue
        top = d.sort_values("mentions", ascending=False).iloc[0]
        bull = d.sort_values("combined_score", ascending=False).iloc[0]
        bear = d.sort_values("combined_score").iloc[0]
        b_word = "most bullish on" if bull["combined_score"] > 0 else "least bearish on"
        r_word = "most bearish on" if bear["combined_score"] < 0 else "least bullish on"
        summaries.append(f"{ex}: {top['name']} drew the most posts ({top['mentions']:,}); the crowd is {b_word} {bull['name']} "
                         f"({bull['combined_score']:+.2f}) and {r_word} {bear['name']} ({bear['combined_score']:+.2f}).")
    sections = "".join(exchange_section(ex, sig, sources_used.get(ex, cfg["exchanges"][ex]["sources"])) for ex in cfg["exchanges"] if (sig["exchange"] == ex).any())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Retail sentiment and next-day outlook</title><style>{CSS}</style></head><body><div class="wrap">
<h1>Retail sentiment and next-day outlook</h1>
<p class="lede">Hong Kong and Korea, ten days of forum and channel posts plus Exa news, scored for tone and set against price levels. Generated {run_time:%d %b %Y, %H:%M} UTC.</p>
{banner}<p class="lede">{html.escape(" ".join(summaries))}</p>
{sections}
{backtest_section(summary, wf)}
<footer><p><b>How to read this.</b> Sentiment runs from -1 (bearish) to +1 (bullish) and blends social posts (70%) with news (30%), with newer and more engaged posts counting more. Position is a stance suggested only when the crowd direction and the model forecast agree; it is not investment advice. Support and resistance come from clustered swing highs and lows over the last 120 daily bars, with classic pivots as a fallback.</p>
<p>The sentiment engine is a multilingual word-list baseline unless the llm engine is enabled. Ten days of data is a small sample, so forecasts are shown with their out-of-sample record rather than as predictions to trade on.</p></footer>
</div><script>{JS}</script></body></html>"""
