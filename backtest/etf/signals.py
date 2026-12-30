"""场内 ETF 信号：x = 分子指数 / 分母指数，以及阈值状态机。"""

import pandas as pd


def compute_x(panel, x_cfg):
    kind = x_cfg.get("kind", "ratio")
    if kind != "ratio":
        raise ValueError(f"暂不支持的 x.kind：{kind}（当前支持 ratio）")
    x = panel["num_close"] / panel["den_close"]
    return x.rename("x")


def desired_positions(x, low, high, initial_position, confirm_days=1):
    """x < low -> low；x > high -> high；其余保持上一仓位。low/high 可为标量或与 x 对齐的序列。

    confirm_days > 1 时，越界条件需连续满足 confirm_days 个交易日才切换仓位。
    """
    confirm_days = int(confirm_days)
    if confirm_days < 1:
        raise ValueError("confirm_days 至少为 1")
    low_is_series = isinstance(low, pd.Series)
    high_is_series = isinstance(high, pd.Series)
    if low_is_series:
        low = low.reindex(x.index)
    if high_is_series:
        high = high.reindex(x.index)
    prev = initial_position
    candidate = None
    streak = 0
    out = []
    for i, val in enumerate(x):
        lo = low.iloc[i] if low_is_series else low
        hi = high.iloc[i] if high_is_series else high
        if pd.isna(val) or pd.isna(lo) or pd.isna(hi):
            candidate = None
            streak = 0
            out.append(prev)
            continue
        side = "low" if val < lo else ("high" if val > hi else None)
        if side is None:
            candidate = None
            streak = 0
            out.append(prev)
            continue
        if side == candidate:
            streak += 1
        else:
            candidate = side
            streak = 1
        if streak >= confirm_days:
            prev = side
        out.append(prev)
    return pd.Series(out, index=x.index, name="desired", dtype="object")
