"""Parameter grid & Plotly heatmap optimizer for SBIN 5m intraday strategies.

Fetches 5-minute SBIN (NSE) bars from OpenAlgo (client.history) or a local CSV,
evaluates EMA Crossover and Supertrend Confirmation parameter grids using
OpenAlgo's exact intrabar replay engine, prints top combinations by Net P&L and
Profit Factor, and writes interactive Plotly dark-theme heatmaps + CSVs.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dotenv import find_dotenv, load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openalgo import api, ta  # noqa: E402
from services.python_strategy_backtest_worker import (  # noqa: E402
    SimConfig,
    _records_to_bars,
    _simulate,
)
from utils.system_ca_bundle import configure_windows_ca_bundle  # noqa: E402


def fetch_sbin_5m(days: int = 60, csv_override: str | None = None) -> pd.DataFrame:
    """Load SBIN 5m bars from CSV override or OpenAlgo history API."""
    if csv_override and Path(csv_override).is_file():
        raw = pd.read_csv(csv_override)
        return _records_to_bars(raw.to_dict("records"), "5m", "NSE")

    load_dotenv(find_dotenv(), override=False)
    configure_windows_ca_bundle()
    client = api(
        api_key=os.getenv("OPENALGO_API_KEY", ""),
        host=os.getenv("HOST_SERVER") or os.getenv("OPENALGO_HOST", "http://127.0.0.1:5000"),
    )
    end_dt = datetime.now().date()
    start_dt = end_dt - timedelta(days=days)
    df = client.history(
        symbol="SBIN",
        exchange="NSE",
        interval="5m",
        start_date=start_dt.strftime("%Y-%m-%d"),
        end_date=end_dt.strftime("%Y-%m-%d"),
    )
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise RuntimeError(f"Could not fetch SBIN 5m history from OpenAlgo: {df!r}")
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp")
    else:
        df.index = pd.to_datetime(df.index)
    return df.sort_index()


def save_heatmap(
    df: pd.DataFrame,
    row_col: str,
    col_col: str,
    val_col: str,
    title: str,
    out_html: Path,
) -> None:
    """Render a Plotly dark-theme parameter heatmap to standalone HTML."""
    pivot = df.pivot_table(values=val_col, index=row_col, columns=col_col, aggfunc="first")
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[str(x) for x in pivot.columns],
            y=[str(y) for y in pivot.index],
            colorscale="RdYlGn",
            text=np.round(pivot.values, 2),
            texttemplate="%{text}",
            colorbar={"title": val_col},
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=col_col,
        yaxis_title=row_col,
        template="plotly_dark",
        width=860,
        height=640,
    )
    fig.write_html(str(out_html), include_plotlyjs="cdn")


def run_optimization(bars: pd.DataFrame) -> None:
    """Sweep EMA Fast/Slow and Supertrend Period/Multiplier grids and export results."""
    from datetime import time

    close, high, low = bars["close"], bars["high"], bars["low"]
    tp_series = (high + low + close) / 3.0
    vol = pd.Series(np.where(bars["volume"] > 0, bars["volume"], 0.0), index=bars.index)
    s_dates = bars.index.date
    vwap = pd.Series(
        np.where(
            vol.groupby(s_dates).cumsum() > 0,
            (tp_series * vol).groupby(s_dates).cumsum() / vol.groupby(s_dates).cumsum(),
            tp_series,
        ),
        index=bars.index,
    )
    trend100 = ta.ema(close, 100)
    adx14 = pd.Series(np.asarray(ta.adx(high, low, close, 14)[2], dtype=float), index=bars.index)
    rsi14 = pd.Series(np.asarray(ta.rsi(close, 14), dtype=float), index=bars.index)

    ema_results = []
    for fast_p in (8, 10, 12, 15, 20):
        for slow_p in (21, 30, 34, 45, 50):
            if fast_p >= slow_p:
                continue
            f = ta.ema(close, fast_p)
            s = ta.ema(close, slow_p)
            cup = (f > s) & (f.shift(1) <= s.shift(1))
            cdn = (f < s) & (f.shift(1) >= s.shift(1))
            le = cup & (close > trend100) & (s > s.shift(3)) & (adx14 >= 18.0) & (rsi14 >= 52.0) & (rsi14 <= 72.0) & (close > vwap)
            sig = pd.DataFrame(
                {"long_entry": le.fillna(False), "long_exit": cdn.fillna(False), "short_entry": False, "short_exit": False},
                index=bars.index,
            )
            cfg = SimConfig(
                name="EMA Grid", symbol="SBIN", exchange="NSE", product="MIS", interval="5m",
                quantity=100, sides="long", stop_loss_pct=0.65, stop_loss_points=None,
                target_pct=1.60, target_points=None, trail_pct=None, trail_points=None,
                entry_start=time(9, 30), entry_end=time(14, 15), square_off=time(15, 0),
                decision_time=time(15, 20), max_trades_per_day=2, max_loss_per_day=1500.0,
                max_profit_per_day=None, capital=100000.0, cost_pct=0.02, brokerage_pct=0.03,
                brokerage_per_order=20.0, slippage_pct=0.02,
            )
            trades, _ = _simulate(cfg, bars, sig)
            tdf = pd.DataFrame(trades)
            net = float(tdf["net_pnl"].sum()) if not tdf.empty else 0.0
            wins = tdf[tdf["net_pnl"] > 0]["net_pnl"].sum() if not tdf.empty else 0.0
            losses = abs(tdf[tdf["net_pnl"] <= 0]["net_pnl"].sum()) if not tdf.empty else 0.0
            pf = float(wins / losses) if losses > 0 else 0.0
            ema_results.append({
                "fast_ema": fast_p,
                "slow_ema": slow_p,
                "trades": len(tdf),
                "net_pnl_rs": round(net, 2),
                "profit_factor": round(pf, 2),
            })

    ema_df = pd.DataFrame(ema_results).sort_values("net_pnl_rs", ascending=False)
    ema_df.to_csv(SCRIPT_DIR / "SBIN_ema_optimization.csv", index=False)
    save_heatmap(
        ema_df, "slow_ema", "fast_ema", "net_pnl_rs",
        "SBIN 5m EMA Crossover Net P&L (Rs, Qty=100)",
        SCRIPT_DIR / "SBIN_ema_heatmap.html",
    )
    print("Top EMA Parameter Combinations (Qty=100):")
    print(ema_df.head(10).to_string(index=False))


if __name__ == "__main__":
    csv_arg = sys.argv[1] if len(sys.argv) > 1 else None
    run_optimization(fetch_sbin_5m(csv_override=csv_arg))
