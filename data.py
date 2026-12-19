"""Balanced daily panels. Rows are dates, columns are assets."""
import numpy as np
import pandas as pd

FIELDS = ("open", "high", "low", "close", "volume", "vwap")


def simulate(seed, days=280, assets=40):
    """Inject weak intraday reversal into the next open-to-open return."""
    rng = np.random.default_rng(seed)
    shock = rng.normal(0, .012, (days, assets))
    ret = rng.normal(.0002, .015, shock.shape)
    ret[2:] -= .22 * shock[:-2]  # signal t predicts return from t+1 to t+2
    op = 50 * np.exp(ret.cumsum(axis=0))
    close = op * np.exp(shock)
    high = np.maximum(op, close) * (1 + rng.uniform(0, .01, op.shape))
    low = np.minimum(op, close) * (1 - rng.uniform(0, .01, op.shape))
    volume = rng.lognormal(13, .6, op.shape)
    dates = pd.bdate_range("2020-01-01", periods=days)
    return pd.DataFrame({
        "date": np.repeat(dates, assets),
        "symbol": np.tile([f"S{i:03}" for i in range(assets)], days),
        **{k: x.ravel() for k, x in zip(
            FIELDS, (op, high, low, close, volume, (op + close) / 2))}
    })


def panel(frame):
    df = frame.copy()
    df["date"] = pd.to_datetime(df.date, errors="raise")
    if df[["date", "symbol"]].isna().any().any():
        raise ValueError("Missing date or symbol")
    wide = df.pivot(index="date", columns="symbol", values=list(FIELDS)).sort_index()
    x = {k: wide[k].to_numpy(dtype=float) for k in FIELDS}
    if any(not np.isfinite(a).all() or (a <= 0).any() for a in x.values()):
        raise ValueError("Use a complete panel with finite positive prices and volume")
    for k in ("open", "close", "vwap"):
        if ((x[k] < x["low"]) | (x[k] > x["high"])).any():
            raise ValueError(f"{k} outside daily range")
    return wide.index, x


def target(op, h):
    """Signal at t close, enter at t+1 open, exit at t+1+h open."""
    y = np.full(op.shape, np.nan)
    y[:-h-1] = op[h+1:] / op[1:-h] - 1
    return y
