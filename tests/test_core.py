import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from sentpipe import demo  # noqa: E402
from sentpipe.apify_sources import normalize_lihkg, normalize_naver, normalize_telegram  # noqa: E402
from sentpipe.features import assign_bars, build_panel  # noqa: E402
from sentpipe.levels import support_resistance  # noqa: E402
from sentpipe.model import walk_forward, wilson  # noqa: E402
from sentpipe.schema import iter_assets, match_assets  # noqa: E402
from sentpipe.sentiment import lexicon_score  # noqa: E402

import yaml  # noqa: E402

CFG = yaml.safe_load(open(Path(__file__).parents[1] / "config.yaml", encoding="utf-8"))
ASSETS = iter_assets(CFG)


def test_lexicon_three_languages_and_negation():
    assert lexicon_score("breakout and strong growth, buy") > 0
    assert lexicon_score("삼성전자 급락 손절 악재") < 0
    assert lexicon_score("騰訊 利好 突破新高") > 0
    assert lexicon_score("this is not bullish") < 0          # negation flips the sign
    assert lexicon_score("nothing to see") == 0


def test_asset_matching_respects_digit_boundaries():
    hk = [a for a in ASSETS if a["exchange"] == "HKEX"]
    assert [a["ticker"] for a in match_assets("騰訊今日大升", hk)] == ["0700.HK"]
    assert match_assets("order 70012 shipped", hk) == []     # 0700 must not match inside 70012


def test_post_to_bar_assignment_uses_local_date_and_weekends():
    idx = pd.DatetimeIndex(["2026-11-26", "2026-11-27", "2026-11-30"])      # Thu, Fri, Mon
    ts = pd.Series(pd.to_datetime(["2026-11-28 02:00", "2026-11-26 20:00"], utc=True))
    # Saturday 10:00 Hong Kong time -> Friday bar; Friday 04:00 Hong Kong time -> Friday bar
    bars = assign_bars(ts, idx, "Asia/Hong_Kong")
    assert bars.iloc[0] == pd.Timestamp("2026-11-27")
    assert bars.iloc[1] == pd.Timestamp("2026-11-27")


def test_normalizers_match_documented_actor_output():
    naver = [{"type": "post", "stockCode": "005930", "title": "t", "text": "x", "writtenAt": "2026-11-08T15:29:55+09:00",
              "postId": "1", "likes": 3, "views": 10, "author": "a", "isHolderVerified": True, "postType": "normal"},
             {"type": "post", "stockCode": "005930", "title": "alert", "postType": "itemNewsPrice", "postId": "2",
              "writtenAt": "2026-11-08T15:30:00+09:00"}]
    df = normalize_naver(naver, [a for a in ASSETS if a["exchange"] == "KRX"], "KRX")
    assert len(df) == 1 and df.loc[0, "is_holder"] and str(df.loc[0, "ts_utc"].tz) == "UTC"
    assert df.loc[0, "ts_utc"].hour == 6                     # 15:29 KST is 06:29 UTC

    tg = [{"rowType": "profile", "channelUsername": "chan", "subscribers": 5000},
          {"rowType": "message", "channelUsername": "chan", "messageId": 9, "text": "騰訊 睇好",
           "date": "2026-11-27T01:00:00+00:00", "views": 100, "totalReactions": 4}]
    df = normalize_telegram(tg, [a for a in ASSETS if a["exchange"] == "HKEX"], "HKEX")
    assert len(df) == 1 and df.loc[0, "followers"] == 5000

    lk = [{"title": "騰訊 業績", "content": "好消息", "create_time": 1795000000, "like_count": 12}]
    assert len(normalize_lihkg(lk, [a for a in ASSETS if a["exchange"] == "HKEX"], "HKEX")) == 1


def test_support_resistance_brackets_price():
    rng = np.random.default_rng(0)
    c = 100 + np.cumsum(rng.normal(0, 1, 150))
    px = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1e6},
                      index=pd.bdate_range(end="2026-12-04", periods=150))
    lv = support_resistance(px)
    assert lv["s2"] < lv["s1"] < c[-1] < lv["r1"] < lv["r2"]


def _panel():
    today = pd.Timestamp("2026-12-04")
    prices = demo.demo_prices(ASSETS, today)
    srcs = {k: v["sources"] for k, v in CFG["exchanges"].items()}
    posts = demo.demo_posts(ASSETS, srcs, prices, today)
    posts["sentiment"] = [lexicon_score(t) for t in posts["text"]]
    news = demo.demo_news(ASSETS, today)
    news["sentiment"] = [lexicon_score(t) for t in news["title"]]
    return build_panel(ASSETS, prices, posts, news, 10, today)


def test_walk_forward_never_trains_on_the_test_day_or_later():
    panel = _panel()
    wf = walk_forward(panel, min_train_dates=3)
    assert len(wf) > 0
    lab = panel.dropna(subset=["target_ret"])
    for d, g in wf.groupby("date"):
        n_before = (lab["date"] < d).sum()
        assert (g["n_train"] == n_before).all()               # training set is exactly the strictly earlier rows
    assert set(wf["model"]) == {"naive", "drift", "price_only", "price_social"}


def test_social_features_do_not_peek_forward():
    """Changing a future day's posts must not change earlier feature rows."""
    today = pd.Timestamp("2026-12-04")
    prices = demo.demo_prices(ASSETS, today)
    srcs = {k: v["sources"] for k, v in CFG["exchanges"].items()}
    posts = demo.demo_posts(ASSETS, srcs, prices, today)
    posts["sentiment"] = [lexicon_score(t) for t in posts["text"]]
    news = demo.demo_news(ASSETS, today).assign(sentiment=0.0)
    base = build_panel(ASSETS, prices, posts, news, 10, today)
    cutoff = base["date"].sort_values().unique()[-2]
    mutated = posts.copy()
    late = mutated["ts_utc"].dt.tz_convert("UTC").dt.tz_localize(None) > pd.Timestamp(cutoff) + pd.Timedelta(days=1)
    mutated.loc[late, "sentiment"] = 1.0
    alt = build_panel(ASSETS, prices, mutated, news, 10, today)
    cols = ["s_wtd", "s_delta", "mention_surge", "bull_ratio"]
    a = base[base["date"] <= cutoff].sort_values(["ticker", "date"])[cols].reset_index(drop=True)
    b = alt[alt["date"] <= cutoff].sort_values(["ticker", "date"])[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_wilson_interval_bounds():
    lo, hi = wilson(6, 10)
    assert 0.25 < lo < 0.6 < hi < 0.9
