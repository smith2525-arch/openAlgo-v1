"""Subprocess worker that replays historical bars through a /python strategy file.

Executed out-of-process as ``python -m services.python_strategy_backtest_worker
<input.json> <output.json>`` so user-authored strategy code never imports into,
mutates or blocks the web server worker.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
import sys
from dataclasses import dataclass, replace
from datetime import datetime, time, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import services.risk as risk_core

IST = ZoneInfo("Asia/Kolkata")
SIGNAL_COLUMNS = ("long_entry", "long_exit", "short_entry", "short_exit")
MINUTES_MAP = {"1m": 1, "3m": 3, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "1h": 60, "60m": 60}
MAX_EQUITY_POINTS = 1200


@dataclass(frozen=True)
class SimConfig:
    """Resolved strategy configuration for a single backtest run."""

    name: str
    symbol: str
    exchange: str
    product: str
    interval: str
    quantity: int
    sides: str
    stop_loss_pct: float | None
    stop_loss_points: float | None
    target_pct: float | None
    target_points: float | None
    trail_pct: float | None
    trail_points: float | None
    entry_start: time | None
    entry_end: time | None
    square_off: time | None
    decision_time: time | None
    max_trades_per_day: int | None
    max_loss_per_day: float | None
    max_profit_per_day: float | None
    capital: float
    cost_pct: float
    brokerage_pct: float | None
    brokerage_per_order: float
    slippage_pct: float


def _parse_hhmm(value: object) -> time | None:
    if value in (None, ""):
        return None
    if isinstance(value, time):
        return value
    parts = str(value).strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected HH:MM time string, got {value!r}")
    return time(int(parts[0]), int(parts[1]))


def _opt_float(mod: ModuleType, attr: str, default: float | None = None) -> float | None:
    val = getattr(mod, attr, default)
    return None if val is None else float(val)


def _opt_int(mod: ModuleType, attr: str, default: int | None = None) -> int | None:
    val = getattr(mod, attr, default)
    return None if val is None else int(val)


def _interval_step(interval: str) -> timedelta:
    if interval == "D":
        return timedelta(days=1)
    if interval not in MINUTES_MAP:
        raise ValueError(f"Unsupported backtest interval {interval!r}")
    return timedelta(minutes=MINUTES_MAP[interval])


def _session_close(exchange: str) -> time:
    cal = {"NSE_INDEX": "NSE", "BSE_INDEX": "BSE", "MCX_INDEX": "MCX"}.get(exchange, exchange)
    return {"MCX": time(23, 30), "CDS": time(17, 0), "BCD": time(17, 0)}.get(cal, time(15, 30))


def _load_module(strategy_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("_openalgo_bt_strategy", strategy_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the strategy module for backtesting.")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_openalgo_bt_strategy"] = module
    spec.loader.exec_module(module)
    return module


def _build_config(mod: ModuleType, payload: dict[str, Any]) -> SimConfig:
    lot_size = int(payload["lot_size"])
    lots_setting = _opt_int(mod, "LOTS")
    raw_qty = int(getattr(mod, "QUANTITY", 1))
    quantity = lots_setting * lot_size if lots_setting is not None else raw_qty
    if quantity <= 0:
        raise ValueError("Strategy QUANTITY must be a positive whole number.")
    if quantity % lot_size != 0:
        raise ValueError(f"QUANTITY {quantity} is not a multiple of lot size {lot_size}.")

    sides = str(getattr(mod, "SIDES", "long")).lower()
    if sides not in ("long", "short", "both"):
        raise ValueError(f"SIDES must be 'long', 'short' or 'both', got {sides!r}.")

    capital_override = payload.get("capital")
    capital = (
        float(capital_override)
        if capital_override is not None
        else float(_opt_float(mod, "CAPITAL", 100000.0) or 100000.0)
    )
    return SimConfig(
        name=str(payload.get("strategy_name") or getattr(mod, "STRATEGY_NAME", strategy_name_of(mod))),
        symbol=str(payload["symbol"]).upper(),
        exchange=str(payload["exchange"]).upper(),
        product=str(getattr(mod, "PRODUCT", "MIS")).upper(),
        interval=str(payload["interval"]),
        quantity=quantity,
        sides=sides,
        stop_loss_pct=_opt_float(mod, "STOP_LOSS_PCT"),
        stop_loss_points=_opt_float(mod, "STOP_LOSS_POINTS"),
        target_pct=_opt_float(mod, "TARGET_PCT"),
        target_points=_opt_float(mod, "TARGET_POINTS"),
        trail_pct=_opt_float(mod, "TRAIL_PCT"),
        trail_points=_opt_float(mod, "TRAIL_POINTS"),
        entry_start=_parse_hhmm(getattr(mod, "ENTRY_START", None)),
        entry_end=_parse_hhmm(getattr(mod, "ENTRY_END", None)),
        square_off=_parse_hhmm(getattr(mod, "SQUARE_OFF", None)),
        decision_time=_parse_hhmm(getattr(mod, "DECISION_TIME", "15:20")),
        max_trades_per_day=_opt_int(mod, "MAX_TRADES_PER_DAY"),
        max_loss_per_day=_opt_float(mod, "MAX_LOSS_PER_DAY"),
        max_profit_per_day=_opt_float(mod, "MAX_PROFIT_PER_DAY"),
        capital=capital,
        cost_pct=float(_opt_float(mod, "COST_PCT", 0.02) or 0.0),
        brokerage_pct=_opt_float(mod, "BROKERAGE_PCT"),
        brokerage_per_order=float(_opt_float(mod, "BROKERAGE_PER_ORDER", 20.0) or 0.0),
        slippage_pct=float(_opt_float(mod, "SLIPPAGE_PCT", 0.02) or 0.0),
    )


def strategy_name_of(mod: ModuleType) -> str:
    file_attr = getattr(mod, "__file__", "")
    return Path(file_attr).stem if file_attr else "Strategy"


def _records_to_bars(
    records: list[dict[str, Any]],
    interval: str,
    exchange: str,
    *,
    allow_weekends: bool = False,
) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    if interval not in ("D", "W", "M"):
        df["timestamp"] = df["timestamp"].dt.tz_localize("UTC").dt.tz_convert(IST)
    df = df.set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep="first")]

    if not allow_weekends and exchange.upper() != "CRYPTO" and interval not in ("W", "M"):
        ist_cal = df.index.tz_localize("UTC").tz_convert(IST) if df.index.tz is None else df.index.tz_convert(IST)
        df = df[np.asarray(ist_cal.weekday < 5)]
        if df.empty:
            return df

    now = datetime.now(IST)
    if interval == "D":
        last = df.index[-1]
        if last.date() >= now.date() and now.time() < _session_close(exchange):
            return df.iloc[:-1]
        return df
    idx = df.index.tz_localize(IST) if df.index.tz is None else df.index.tz_convert(IST)
    return df[np.asarray(idx + _interval_step(interval) <= now)]


def _signal_frame(mod: ModuleType, df: pd.DataFrame) -> pd.DataFrame:
    signals_fn = getattr(mod, "signals", None)
    if not callable(signals_fn):
        raise ValueError("Strategy does not define a callable signals(df) function.")
    produced = signals_fn(df)
    if isinstance(produced, pd.DataFrame):
        mapping: dict[str, Any] = {col: produced[col] for col in produced.columns}
    elif isinstance(produced, dict):
        mapping = dict(produced)
    else:
        raise ValueError("signals(df) must return a pandas DataFrame or dict of boolean columns.")

    if not any(col in mapping for col in SIGNAL_COLUMNS):
        raise ValueError(f"signals(df) must return at least one of {', '.join(SIGNAL_COLUMNS)}.")

    frame = pd.DataFrame(index=df.index)
    for key in SIGNAL_COLUMNS:
        raw = mapping.get(key, False)
        if isinstance(raw, pd.Series):
            series = raw.reindex(df.index)
        elif np.isscalar(raw):
            series = pd.Series(raw, index=df.index)
        else:
            arr = np.asarray(raw)
            if len(arr) != len(df):
                raise ValueError(f"signals(df)[{key!r}] length {len(arr)} != bars length {len(df)}.")
            series = pd.Series(arr, index=df.index)
        frame[key] = series.astype("object").where(series.notna(), False).astype(bool)
    return frame


def _check_lookahead(mod: ModuleType, bars: pd.DataFrame, full: pd.DataFrame) -> str | None:
    if len(bars) < 120:
        return None
    cuts = np.linspace(len(bars) * 0.5, len(bars) - 2, 6).astype(int)
    for cut in cuts:
        part = _signal_frame(mod, bars.iloc[: int(cut) + 1]).iloc[-1]
        if not part.equals(full.iloc[int(cut)]):
            stamp = str(bars.index[int(cut)])
            return (
                f"Lookahead detected at {stamp}: signals(df) changes its past output when future "
                "bars are added, so live trading cannot reproduce this backtest."
            )
    return None


def _distance(entry: float, pct: float | None, points: float | None) -> float | None:
    if points:
        return float(points)
    if pct:
        return entry * float(pct) / 100.0
    return None


def _make_position_risk(cfg: SimConfig, side: str, entry: float) -> risk_core.PositionRisk:
    stop_gap = _distance(entry, cfg.stop_loss_pct, cfg.stop_loss_points)
    target_gap = _distance(entry, cfg.target_pct, cfg.target_points)
    trail_gap = _distance(entry, cfg.trail_pct, cfg.trail_points)
    is_long = side == "BUY"
    stop = None if stop_gap is None else (entry - stop_gap if is_long else entry + stop_gap)
    target = None if target_gap is None else (entry + target_gap if is_long else entry - target_gap)
    return risk_core.PositionRisk(
        identifier=cfg.symbol,
        side=side,
        entry_price=entry,
        quantity=cfg.quantity,
        stop_price=stop,
        initial_stop_price=stop,
        target_price=target,
        trailing_enabled=bool(trail_gap),
        trail_step=float(trail_gap or 0.0),
        trail_trigger=float(trail_gap or risk_core.DEFAULT_TRAIL_TRIGGER),
    )


def _allowed(cfg: SimConfig, side: str) -> bool:
    return cfg.sides == "both" or (cfg.sides == "long") == (side == "BUY")


def _in_entry_window(cfg: SimConfig, moment: datetime) -> bool:
    clock = moment.time()
    if cfg.entry_start and clock < cfg.entry_start:
        return False
    if cfg.entry_end and clock > cfg.entry_end:
        return False
    return not (cfg.square_off and clock >= cfg.square_off)


def _order_cost(cfg: SimConfig, price: float, qty: int) -> float:
    turnover = price * qty
    brokerage = cfg.brokerage_per_order
    if cfg.brokerage_pct is not None:
        brokerage = min(brokerage, turnover * cfg.brokerage_pct / 100.0)
    return turnover * cfg.cost_pct / 100.0 + brokerage


def _aware_ist(ts: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(ts)
    return stamp.tz_localize(IST) if stamp.tzinfo is None else stamp.tz_convert(IST)


def _breach_reason(decision: risk_core.RiskDecision, before: risk_core.PositionRisk) -> str:
    if decision.reason == risk_core.BreachReason.STOP:
        moved = before.initial_stop_price is not None and decision.stop_price != before.initial_stop_price
        return "trailing stop" if moved else "stop loss"
    if decision.reason == risk_core.BreachReason.TARGET:
        return "target"
    return decision.reason.value


def _fill_price(decision: risk_core.RiskDecision, point: float, is_open: bool) -> float:
    if is_open:
        return point
    if decision.reason == risk_core.BreachReason.STOP and decision.stop_price is not None:
        return float(decision.stop_price)
    if decision.reason == risk_core.BreachReason.TARGET and decision.target_price is not None:
        return float(decision.target_price)
    return point


def _step_bar_risk(
    pos: dict[str, Any],
    bar: pd.Series,
    ts: Any,
    limits: risk_core.AggregateRisk | None,
    day_pnl: float,
    close_fn: Any,
) -> tuple[risk_core.AggregateRisk | None, bool]:
    o_px, h_px, l_px, c_px = (float(bar[k]) for k in ("open", "high", "low", "close"))
    path = [o_px, l_px, h_px, c_px] if pos["side"] == "BUY" else [o_px, h_px, l_px, c_px]
    halted = False
    for idx, point in enumerate(path):
        before: risk_core.PositionRisk = pos["risk"]
        decision = risk_core.evaluate_position(before, point)
        if decision.evaluated:
            pos["risk"] = replace(
                before,
                stop_price=decision.stop_price,
                highest_price=decision.highest_price,
                lowest_price=decision.lowest_price,
            )
        if decision.breached:
            close_fn(_fill_price(decision, point, idx == 0), ts, _breach_reason(decision, before))
            break
        if limits is not None:
            sign = 1 if pos["side"] == "BUY" else -1
            open_pnl = sign * (point - float(pos["entry"])) * int(pos["qty"])
            verdict = risk_core.evaluate_aggregate(limits, day_pnl, open_pnl)
            limits = replace(
                limits,
                peak_pnl=verdict.peak_pnl,
                trough_pnl=verdict.trough_pnl,
                lock_armed=verdict.lock_armed,
                lock_floor=verdict.lock_floor,
            )
            if verdict.breached:
                close_fn(point, ts, "daily limit")
                halted = True
                break
    return limits, halted


def _bar_intent(
    cfg: SimConfig,
    pos_side: str | None,
    row: pd.Series,
    can_enter: bool,
) -> str | None:
    want: str | None = None
    if (pos_side == "BUY" and bool(row.long_exit)) or (pos_side == "SELL" and bool(row.short_exit)):
        want = "EXIT"
    if pos_side == "BUY" and bool(row.short_entry) and _allowed(cfg, "SELL"):
        want = "REVERSE:SELL"
    elif pos_side == "SELL" and bool(row.long_entry) and _allowed(cfg, "BUY"):
        want = "REVERSE:BUY"
    if pos_side is None and can_enter:
        if bool(row.long_entry) and _allowed(cfg, "BUY"):
            want = "BUY"
        elif bool(row.short_entry) and _allowed(cfg, "SELL"):
            want = "SELL"
    if want and want.startswith("REVERSE") and not can_enter:
        return "EXIT"
    return want


def _simulate(
    cfg: SimConfig, bars: pd.DataFrame, sig: pd.DataFrame
) -> tuple[list[dict[str, Any]], list[tuple[Any, float, bool]]]:
    daily = cfg.interval == "D"
    step = _interval_step(cfg.interval)
    slip = cfg.slippage_pct / 100.0
    trades: list[dict[str, Any]] = []
    curve: list[tuple[Any, float, bool]] = []
    pos: dict[str, Any] = {"side": None, "qty": 0, "entry": 0.0, "time": None, "risk": None}
    book: dict[str, Any] = {"total": 0.0, "day_pnl": 0.0, "count": 0, "halted": False, "day": None}
    limits0 = (
        None
        if cfg.max_loss_per_day is None and cfg.max_profit_per_day is None
        else risk_core.AggregateRisk(
            combined_stoploss=cfg.max_loss_per_day, combined_target=cfg.max_profit_per_day
        )
    )
    limits = limits0
    pending: str | None = None

    def close_pos(price: float, when: Any, reason: str) -> None:
        side, qty, entry = str(pos["side"]), int(pos["qty"]), float(pos["entry"])
        sign = 1 if side == "BUY" else -1
        fill = price * (1 - slip) if side == "BUY" else price * (1 + slip)
        gross = sign * (fill - entry) * qty
        cost = _order_cost(cfg, entry, qty) + _order_cost(cfg, fill, qty)
        trades.append(
            {
                "entry_time": _aware_ist(pos["time"]).isoformat(),
                "exit_time": _aware_ist(when).isoformat(),
                "side": "BUY" if sign > 0 else "SELL",
                "quantity": qty,
                "entry": round(entry, 2),
                "exit": round(fill, 2),
                "gross_pnl": round(gross, 2),
                "charges": round(cost, 2),
                "net_pnl": round(gross - cost, 2),
                "reason": reason,
            }
        )
        book["total"] += gross - cost
        book["day_pnl"] += gross - cost
        pos.update(side=None, qty=0, entry=0.0, time=None, risk=None)

    def open_pos(side: str, price: float, when: Any) -> None:
        entry = price * (1 + slip) if side == "BUY" else price * (1 - slip)
        pos.update(
            side=side,
            qty=cfg.quantity,
            entry=entry,
            time=when,
            risk=_make_position_risk(cfg, side, entry),
        )
        book["count"] += 1

    for i in range(len(bars)):
        bar, ts = bars.iloc[i], bars.index[i]
        moment = _aware_ist(ts)
        if book["day"] != moment.date():
            if pending and cfg.square_off and not daily:
                pending = None
            book.update(day=moment.date(), day_pnl=0.0, count=0, halted=False)
            limits = limits0

        opening = float(bar["open"])
        if pending and not daily:
            if pending.startswith(("EXIT", "REVERSE")) and pos["side"]:
                close_pos(opening, ts, "exit signal")
            if (
                (pending in ("BUY", "SELL") or pending.startswith("REVERSE"))
                and not pos["side"]
                and not book["halted"]
            ):
                open_pos(pending.split(":")[-1], opening, ts)
            pending = None

        if not daily and cfg.square_off and moment.time() >= cfg.square_off and pos["side"]:
            close_pos(opening, ts, "square-off time")

        if pos["side"]:
            limits, hit_daily = _step_bar_risk(
                pos, bar, ts, limits, float(book["day_pnl"]), close_pos
            )
            if hit_daily:
                book["halted"] = True

        decided_at = moment + (timedelta(0) if daily else step)
        can_enter = (
            not book["halted"]
            and _in_entry_window(cfg, decided_at)
            and not (cfg.max_trades_per_day and int(book["count"]) >= cfg.max_trades_per_day)
        )
        want = _bar_intent(cfg, pos["side"], sig.iloc[i], can_enter)
        closing = float(bar["close"])
        if daily and want:
            if want.startswith(("EXIT", "REVERSE")) and pos["side"]:
                close_pos(closing, ts, "exit signal")
            if (want in ("BUY", "SELL") or want.startswith("REVERSE")) and not pos["side"]:
                open_pos(want.split(":")[-1], closing, ts)
        elif want:
            pending = want

        sign = 1 if pos["side"] == "BUY" else -1
        marked = sign * (closing - float(pos["entry"])) * int(pos["qty"]) if pos["side"] else 0.0
        curve.append((ts, cfg.capital + float(book["total"]) + marked, bool(pos["side"])))

    if pos["side"]:
        close_pos(float(bars["close"].iloc[-1]), bars.index[-1], "end of data")
        curve[-1] = (curve[-1][0], cfg.capital + float(book["total"]), False)

    return trades, curve


def _downsample_curve(curve: list[tuple[Any, float, bool]]) -> list[dict[str, Any]]:
    if not curve:
        return []
    equities = np.asarray([pt[1] for pt in curve], dtype=np.float64)
    peaks = np.maximum.accumulate(equities)
    drawdowns = np.where(peaks > 0, (equities / peaks - 1.0) * 100.0, 0.0)

    total = len(curve)
    if total <= MAX_EQUITY_POINTS:
        indices = list(range(total))
    else:
        step = math.ceil(total / MAX_EQUITY_POINTS)
        chosen = set(range(0, total, step))
        chosen.update({0, total - 1, int(np.argmax(equities)), int(np.argmin(drawdowns))})
        indices = sorted(chosen)

    points: list[dict[str, Any]] = []
    for idx in indices:
        stamp = _aware_ist(curve[idx][0])
        points.append(
            {
                "time": int(stamp.timestamp()),
                "timestamp": stamp.isoformat(),
                "equity": round(float(equities[idx]), 2),
                "drawdown_pct": round(float(drawdowns[idx]), 2),
            }
        )
    return points


def _build_summary(
    cfg: SimConfig,
    bars: pd.DataFrame,
    trades: list[dict[str, Any]],
    curve: list[tuple[Any, float, bool]],
    lookahead_warning: str | None,
    universe_bars: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    equities = np.asarray([pt[1] for pt in curve], dtype=np.float64)
    peaks = np.maximum.accumulate(equities) if len(equities) else np.empty(0)
    max_dd_pct = float(((equities / peaks - 1.0) * 100.0).min()) if len(equities) else 0.0
    exposure_pct = float(np.mean([1.0 if pt[2] else 0.0 for pt in curve]) * 100.0) if curve else 0.0
    if universe_bars and len(universe_bars) > 1:
        bh_list = [
            ((float(df["close"].iloc[-1]) / float(df["close"].iloc[0])) - 1.0) * 100.0
            for df in universe_bars.values()
            if len(df) >= 2 and float(df["close"].iloc[0]) > 0
        ]
        buy_hold_pct = float(np.mean(bh_list)) if bh_list else 0.0
    else:
        first_close, last_close = float(bars["close"].iloc[0]), float(bars["close"].iloc[-1])
        buy_hold_pct = ((last_close / first_close) - 1.0) * 100.0 if first_close > 0 else 0.0

    nets = [float(t["net_pnl"]) for t in trades]
    wins = [v for v in nets if v > 0]
    losses = [v for v in nets if v <= 0]
    gross_pnl = sum(float(t["gross_pnl"]) for t in trades)
    total_charges = sum(float(t["charges"]) for t in trades)
    net_pnl = sum(nets)
    loss_sum = abs(sum(losses))
    profit_factor = round(sum(wins) / loss_sum, 2) if loss_sum > 0 else None

    reasons: dict[str, int] = {}
    for trade in trades:
        reason = str(trade["reason"])
        reasons[reason] = reasons.get(reason, 0) + 1

    return {
        "strategy_name": cfg.name,
        "symbol": cfg.symbol,
        "exchange": cfg.exchange,
        "product": cfg.product,
        "interval": cfg.interval,
        "quantity": cfg.quantity,
        "sides": cfg.sides,
        "bars_count": len(bars),
        "capital": round(cfg.capital, 2),
        "end_equity": round(cfg.capital + net_pnl, 2),
        "gross_pnl": round(gross_pnl, 2),
        "total_charges": round(total_charges, 2),
        "net_pnl": round(net_pnl, 2),
        "return_pct": round((net_pnl / cfg.capital) * 100.0, 2) if cfg.capital > 0 else 0.0,
        "buy_and_hold_pct": round(buy_hold_pct, 2),
        "total_trades": len(trades),
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate_pct": round((len(wins) / len(trades)) * 100.0, 2) if trades else 0.0,
        "profit_factor": profit_factor,
        "avg_win": round(sum(wins) / len(wins), 2) if wins else 0.0,
        "avg_loss": round(sum(losses) / len(losses), 2) if losses else 0.0,
        "largest_win": round(max(wins), 2) if wins else 0.0,
        "largest_loss": round(min(nets), 2) if nets else 0.0,
        "max_drawdown_pct": round(max_dd_pct, 2),
        "exposure_pct": round(exposure_pct, 2),
        "exit_reasons": reasons,
        "lookahead_warning": lookahead_warning,
        "trades": trades,
        "equity_curve": _downsample_curve(curve),
    }


def run_worker(input_path: Path, output_path: Path) -> int:
    """Execute one isolated strategy backtest from input JSON to output JSON."""
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    mod = _load_module(Path(payload["strategy_path"]))
    cfg = _build_config(mod, payload)
    allow_wk = bool(getattr(mod, "ALLOW_WEEKEND_SESSIONS", False))
    bars = _records_to_bars(payload["records"], cfg.interval, cfg.exchange, allow_weekends=allow_wk)
    if len(bars) < 30:
        output_path.write_text(
            json.dumps(
                {
                    "status": "error",
                    "message": (
                        f"Only {len(bars)} closed {cfg.interval} bars were returned for "
                        f"{cfg.symbol} ({cfg.exchange}). Choose a wider date range or download "
                        "more history in Historify."
                    ),
                }
            ),
            encoding="utf-8",
        )
        return 1

    raw_univ = payload.get("universe_records")
    universe_bars: dict[str, pd.DataFrame] | None = None
    if isinstance(raw_univ, dict):
        built = {
            str(sym).upper(): _records_to_bars(recs, cfg.interval, cfg.exchange, allow_weekends=allow_wk)
            for sym, recs in raw_univ.items()
            if isinstance(recs, list)
        }
        universe_bars = {sym: df for sym, df in built.items() if len(df) >= 30}

    custom_bt = getattr(mod, "simulate_custom_backtest", None)
    if callable(custom_bt):
        if len(inspect.signature(custom_bt).parameters) >= 3:
            trades, curve, lookahead_warning = custom_bt(bars, cfg, universe_bars)
        else:
            trades, curve, lookahead_warning = custom_bt(bars, cfg)
    else:
        sig = _signal_frame(mod, bars)
        lookahead_warning = _check_lookahead(mod, bars, sig)
        trades, curve = _simulate(cfg, bars, sig)
    summary = _build_summary(cfg, bars, trades, curve, lookahead_warning, universe_bars)
    output_path.write_text(json.dumps({"status": "success", "data": summary}), encoding="utf-8")
    return 0


def main() -> int:
    """CLI entry point invoked by python_strategy_backtest_service."""
    if len(sys.argv) != 3:
        return 2
    in_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    try:
        return run_worker(in_path, out_path)
    except Exception as exc:  # Boundary of isolated worker subprocess
        out_path.write_text(
            json.dumps({"status": "error", "message": f"Strategy execution failed: {exc}"}),
            encoding="utf-8",
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
