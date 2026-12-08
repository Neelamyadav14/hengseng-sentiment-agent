"""Next-bar (n+1) return model with strict walk-forward validation.

Target: close[t+1] / close[t] - 1, converted back to a price forecast.
Models compared on exactly the same out-of-sample rows:
  naive        predicts no change (price at n+1 equals price at n); the bar to beat
  drift        predicts the mean return seen in training
  price_only   Ridge on price features
  price_social Ridge on price + sentiment features
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import PRICE_FEATURES, SOCIAL_FEATURES

FEATURE_SETS = {
    "price_only": PRICE_FEATURES + ["is_hk"],
    "price_social": PRICE_FEATURES + SOCIAL_FEATURES + ["is_hk"],
}
MODEL_ORDER = ["naive", "drift", "price_only", "price_social"]


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame, feats: list[str], alpha: float) -> np.ndarray:
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    pipe.fit(train[feats].fillna(0.0), train["target_ret"])
    return pipe.predict(test[feats].fillna(0.0))


def walk_forward(panel: pd.DataFrame, min_train_dates: int = 3, alpha: float = 5.0) -> pd.DataFrame:
    """Expanding-window evaluation. For test date d the model sees only rows with date < d,
    whose targets were all realised by the close of d. Returns one row per (model, test row)."""
    lab = panel.dropna(subset=["target_ret"]).sort_values("date")
    dates = sorted(lab["date"].unique())
    out = []
    for k in range(min_train_dates, len(dates)):
        d = dates[k]
        train, test = lab[lab["date"] < d], lab[lab["date"] == d]
        preds = {"naive": np.zeros(len(test)), "drift": np.full(len(test), train["target_ret"].mean())}
        for name, feats in FEATURE_SETS.items():
            preds[name] = _fit_predict(train, test, feats, alpha)
        for name, p in preds.items():
            res = test[["exchange", "ticker", "date", "close", "target_ret"]].copy()
            res["model"], res["pred_ret"] = name, p
            res["n_train"] = len(train)
            out.append(res)
    if not out:
        return pd.DataFrame(columns=["exchange", "ticker", "date", "close", "target_ret", "model", "pred_ret", "n_train"])
    df = pd.concat(out, ignore_index=True)
    df["pred_price"] = df["close"] * (1 + df["pred_ret"])
    df["actual_price"] = df["close"] * (1 + df["target_ret"])
    df["abs_err_pct"] = (df["pred_ret"] - df["target_ret"]).abs() * 100
    return df


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def summarise(wf: pd.DataFrame) -> pd.DataFrame:
    """Metrics per model, overall and per exchange."""
    if wf.empty:
        return pd.DataFrame()
    rows = []
    naive_mae = {}
    for scope, sub in [("ALL", wf)] + [(e, wf[wf["exchange"] == e]) for e in wf["exchange"].unique()]:
        naive_mae[scope] = sub[sub["model"] == "naive"]["abs_err_pct"].mean()
        for m in MODEL_ORDER:
            s = sub[sub["model"] == m]
            if s.empty:
                continue
            moved = s[s["target_ret"] != 0]
            hit = int(((np.sign(moved["pred_ret"]) == np.sign(moved["target_ret"]))).sum())
            lo, hi = wilson(hit, len(moved))
            if m == "naive":  # predicts no move, so "direction" is undefined
                hit, lo, hi = None, np.nan, np.nan
            mae = s["abs_err_pct"].mean()
            rows.append({
                "scope": scope, "model": m, "n": len(s), "mae_pct": mae,
                "rmse_pct": float(np.sqrt(((s["pred_ret"] - s["target_ret"]) ** 2).mean()) * 100),
                "direction_acc": hit / len(moved) if (len(moved) and hit is not None) else np.nan,
                "dir_ci_low": lo, "dir_ci_high": hi,
                "skill_vs_naive": 1 - mae / naive_mae[scope] if naive_mae[scope] else np.nan,
            })
    return pd.DataFrame(rows)


def forecast_next(panel: pd.DataFrame, alpha: float = 5.0) -> pd.DataFrame:
    """Fit on every labelled row, then predict n+1 for each ticker's latest bar."""
    lab = panel.dropna(subset=["target_ret"])
    latest = panel.sort_values("date").groupby("ticker").tail(1)
    out = latest[["exchange", "ticker", "date", "close"]].copy()
    for name, feats in FEATURE_SETS.items():
        out[f"pred_ret_{name}"] = _fit_predict(lab, latest, feats, alpha) if len(lab) >= 8 else 0.0
    out["pred_ret"] = out["pred_ret_price_social"]
    out["pred_price"] = out["close"] * (1 + out["pred_ret"])
    return out.reset_index(drop=True)


def score_forecast_log(log: pd.DataFrame, prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Fill in actual outcomes for forecasts whose target bar has now closed."""
    rows = []
    for _, r in log.iterrows():
        px = prices.get(r["ticker"])
        later = px[px.index > pd.Timestamp(r["base_date"])] if px is not None else None
        if later is None or later.empty:
            rows.append({**r, "actual_date": None, "actual_price": np.nan})
            continue
        rows.append({**r, "actual_date": later.index[0].date().isoformat(), "actual_price": float(later["close"].iloc[0])})
    df = pd.DataFrame(rows)
    if "actual_price" in df:
        df["error_pct"] = (df["pred_price"] / df["actual_price"] - 1) * 100
        df["direction_ok"] = np.sign(df["pred_price"] - df["base_close"]) == np.sign(df["actual_price"] - df["base_close"])
    return df
