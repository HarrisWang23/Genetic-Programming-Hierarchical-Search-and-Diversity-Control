import numpy as np
import pandas as pd


def unit(a):
    centered = a - a.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(centered, axis=-1, keepdims=True)
    return centered / np.where(norm > 1e-12, norm, np.nan)


def daily_ic(a, b):
    return (unit(a) * unit(b)).sum(axis=1)


def signature(a, mode):
    if mode == "exact":
        return unit(a).ravel() / np.sqrt(len(a))
    # U[:, 0] is proportional to the first PC score time series.
    u, s, _ = np.linalg.svd(a - a.mean(axis=0), full_matrices=False)
    return unit(u[:, 0]) if s[0] > 1e-12 else np.full(len(a), np.nan)


def report(a, y):
    def rank(x):
        return pd.DataFrame(x).rank(axis=1).to_numpy()
    ic = daily_ic(a, y)
    sd = ic.std(ddof=1)
    return dict(test_ic=ic.mean(), rank_ic=daily_ic(rank(a), rank(y)).mean(),
                icir=ic.mean() / sd if sd > 1e-12 else np.nan)


def backtest(scores, returns, dates, h, cost_bps):
    """Non-overlapping quintiles. Charge buys and sells on traded notional."""
    groups = 5
    old = np.zeros((groups, scores.shape[1]))
    rows = []
    for t in range(0, len(scores), h):
        w = np.zeros_like(old)
        for i, ids in enumerate(np.array_split(np.argsort(scores[t], kind="stable"), groups)):
            w[i, ids] = 1 / len(ids)
        traded = abs(w - old).sum(axis=1)
        end = w * (1 + returns[t])
        gross = end.sum(axis=1)
        if t + h >= len(scores):
            traded += gross  # liquidate at the last exit
        net = gross - 1 - traded * cost_bps / 10000
        rows.append([dates[t], dates[t+1], dates[t+1+h], *net, traded[-1]])
        old = end / gross[:, None]
    df = pd.DataFrame(rows, columns=["signal", "entry", "exit", "q1", "q2", "q3",
                                     "q4", "q5", "q5_traded"])
    for q in ("q1", "q2", "q3", "q4", "q5"):
        df[q + "_nav"] = (1 + df[q]).cumprod()
    return df
