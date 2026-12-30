"""比较「x 越界连续确认 N 天后一次性全仓切换」与原始次日切换。

口径与 strategies/etf/cyb_dividend.yaml 一致（2019-01-18 起、T 日收盘信号、
T+1 开盘成交、初始空仓、佣金万2.354/最低5元）。输出原始回测结果到
results/confirm_days/，不做结论判断。
"""

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.common.market_data import load_panel  # noqa: E402
from backtest.common.metrics import compute_metrics, period_metrics  # noqa: E402
from backtest.etf.config import load_config  # noqa: E402
from backtest.etf.engine import run_backtest  # noqa: E402
from backtest.etf.signals import compute_x  # noqa: E402

CONFIG = ROOT / "strategies" / "etf" / "cyb_dividend.yaml"
OUT_DIR = ROOT / "results" / "confirm_days"
CONFIRM_DAYS = (1, 2, 3, 4, 5)
LOWS = [0.17, 0.18, 0.19, 0.20, 0.21, 0.22, 0.23]
HIGHS = [0.32, 0.34, 0.36, 0.38, 0.40]
SPLIT = pd.Timestamp("2023-01-01")


def main():
    cfg = load_config(CONFIG)
    panel, _ = load_panel(cfg)
    x = compute_x(panel, cfg["x"])
    low0 = float(cfg["thresholds"]["low"])
    high0 = float(cfg["thresholds"]["high"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for days in CONFIRM_DAYS:
        run_cfg = {**cfg, "signal": {"confirm_days": days}}
        res = run_backtest(panel, x, low0, high0, run_cfg)
        full = compute_metrics(res.nav, res.trades, res.positions)
        is_m = period_metrics(res, None, SPLIT - pd.Timedelta(days=1))
        oos_m = period_metrics(res, SPLIT, None)
        rows.append({
            "confirm_days": days,
            "low": low0,
            "high": high0,
            **{f"full_{k}": v for k, v in full.items()},
            **{f"is_{k}": v for k, v in is_m.items()},
            **{f"oos_{k}": v for k, v in oos_m.items()},
        })
        res.trades.to_csv(OUT_DIR / f"trades_n{days}.csv", index=False, float_format="%.6f")

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "summary.csv", index=False, float_format="%.8f")

    grid = []
    for days in CONFIRM_DAYS:
        run_cfg = {**cfg, "signal": {"confirm_days": days}}
        for low in LOWS:
            for high in HIGHS:
                res = run_backtest(panel, x, low, high, run_cfg)
                full = compute_metrics(res.nav, res.trades, res.positions)
                is_m = period_metrics(res, None, SPLIT - pd.Timedelta(days=1))
                oos_m = period_metrics(res, SPLIT, None)
                grid.append({
                    "confirm_days": days,
                    "low": low,
                    "high": high,
                    **{f"full_{k}": v for k, v in full.items()},
                    **{f"is_{k}": v for k, v in is_m.items()},
                    **{f"oos_{k}": v for k, v in oos_m.items()},
                })
    pd.DataFrame(grid).to_csv(OUT_DIR / "grid.csv", index=False, float_format="%.8f")

    # 成交延迟敏感性：确认天数 × 额外执行延迟交易日数
    lag_rows = []
    for days in CONFIRM_DAYS:
        for extra in (0, 1, 2, 3, 5, 10):
            run_cfg = {
                **cfg,
                "signal": {"confirm_days": days},
                "execution": {"price": "open", "lag": 1 + extra},
            }
            res = run_backtest(panel, x, low0, high0, run_cfg)
            full = compute_metrics(res.nav, res.trades, res.positions)
            lag_rows.append({
                "confirm_days": days,
                "lag": 1 + extra,
                **{k: full[k] for k in ("cagr", "sharpe", "max_drawdown", "trades")},
                "trade_dates": ";".join(str(d.date()) for d in res.trades["date"]),
            })
    pd.DataFrame(lag_rows).to_csv(
        OUT_DIR / "lag_sensitivity.csv", index=False, float_format="%.8f"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
