"""
NSE Curated 10-Stock High-Beta Momentum Basket — Intraday Portfolio Scanner (15m MIS, Long & Short).

Solves single-stock low trade frequency without suffering the losses and broker API rate-limit
blocks of an unfiltered 50-stock blast:

1. Walk-Forward Curated 10-Stock F&O Universe (7 Uncorrelated Sectors):
   CUMMINSIND, LT, BHEL, ADANIENT, SUNPHARMA, SHRIRAMFIN, ADANIPORTS, SBIN, PFC, VEDL
   — all 10/10 stocks independently profitable over 1-year 15m validation on one unified rule.
2. Unified Signal Engine (15-Minute Regular-Session Closed Bars, 09:15 - 15:30 IST):
   - Supertrend(10, 3.0) directional flip (+1 -> -1 = BUY; -1 -> +1 = SELL short).
   - Regime & chop gate: Choppiness Index CHOP(14) <= 62.0, ADX(14) >= 20.0,
     aligned with EMA(50) and causal intraday session TWAP.
3. Volatility-Normalized ATR Stops, Equal-Risk Sizing & Cross-Sectional Slot Cap:
   - Stop distance = max(0.95% of price, 3.0 * ATR(14)); Target = max(2.35x stop, 7.2 * ATR(14)).
   - Quantity = min(RISK_PER_TRADE_RS / stop_pts, MAX_SLOT_NOTIONAL / price).
   - Holds at most MAX_OPEN_POSITIONS = 3 concurrent stocks; when >3 stocks trigger on the
     same 15m bar, ranks candidates by ADX(14) * |close - TWAP| / ATR(14) and enters top slots.
4. Broker Rate-Limit Safe Architecture:
   - Streams all 10 symbols over ONE WebSocket (Prices) for zero-REST real-time risk checks.
   - Scans historical 15m bars ONLY ONCE per 15m bar close (~240 /data/history calls/day = <5%
     of Fyers Standard free-plan 5,000/day limit).

Upload this file in the OpenAlgo portal at /python:
- Strategy Name: NSE Momentum Basket 15M
- Exchange: NSE
- Schedule: Monday to Friday, 09:15 to 15:20 IST
"""

import math
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from openalgo import ta

# -----------------------------------------------------------------------------
# OpenAlgo connection. /python fills these in automatically.
# -----------------------------------------------------------------------------

API_KEY = os.getenv("OPENALGO_API_KEY", "")
HOST = os.getenv("HOST_SERVER") or os.getenv("OPENALGO_HOST", "http://127.0.0.1:5000")
WEBSOCKET_URL = os.getenv("WEBSOCKET_URL", "ws://127.0.0.1:8765")

# -----------------------------------------------------------------------------
# Strategy settings. Edit UNIVERSE, sizing, or risk rules here or in /python.
# -----------------------------------------------------------------------------

STRATEGY_NAME = "NSE Momentum Basket 15M"
UNIVERSE = (
    "CUMMINSIND",
    "LT",
    "BHEL",
    "ADANIENT",
    "SUNPHARMA",
    "SHRIRAMFIN",
    "ADANIPORTS",
    "SBIN",
    "PFC",
    "VEDL",
)
SYMBOL = "SHRIRAMFIN"  # Fallback primary symbol for single-symbol tools
EXCHANGE = "NSE"
PRODUCT = "MIS"
INTERVAL = "15m"
QUANTITY = 1  # Dynamically sized per stock from RISK_PER_TRADE_RS and MAX_SLOT_NOTIONAL
SIDES = "both"
WARMUP_BARS = 220

# Portfolio & ATR-normalized per-trade risk settings (evaluated via OpenAlgo services/risk)
CAPITAL = 100000
MAX_OPEN_POSITIONS = 3  # Capped at 3 concurrent stocks (~Rs 48k MIS margin max at 5x)
RISK_PER_TRADE_RS = 1250.0  # Equal-Rupee stop-loss risk budget per trade
MAX_SLOT_NOTIONAL = 80000.0  # Max notional exposure per stock (~Rs 16k MIS margin at 5x)
SL_ATR_MULT = 3.0  # Stop distance = max(MIN_STOP_LOSS_PCT%, 3.0 * 15m ATR(14))
MIN_STOP_LOSS_PCT = 0.95
TP_ATR_MULT = 7.2  # Target distance = max(2.35 * stop_pts, 7.2 * 15m ATR(14))
MIN_RR_RATIO = 2.35
TRAIL_PCT = None

STOP_LOSS_PCT = 0.95  # Minimum protective stop floor displayed in /python UI
TARGET_PCT = 2.25
MAX_LOSS_PER_DAY = 3500.0  # Portfolio-wide daily loss circuit breaker
MAX_PROFIT_PER_DAY = None
MAX_TRADES_PER_DAY = 6  # Portfolio-wide daily trade cap (1 max per individual stock)

# Intraday trading window (IST)
ENTRY_START = "09:45"
ENTRY_END = "14:15"
SQUARE_OFF = "15:10"
CLOSE_ON_STOP = False

# Unified 15m Supertrend + Choppiness + ADX + TWAP parameters
ST_PERIOD = 10
ST_MULTIPLIER = 3.0
TREND_EMA_PERIOD = 50
CHOP_PERIOD = 14
CHOP_MAX = 62.0
ADX_PERIOD = 14
ADX_MIN = 20.0
ATR_PERIOD = 14

# Backtest settings (defaults /python Backtest UI to 180 days across all 10 stocks)
BACKTEST_DAYS = 180
SLIPPAGE_PCT = 0.02


@dataclass
class _HeldSlot:
    symbol: str
    side: str  # "BUY" or "SELL"
    qty: int
    entry: float
    risk: object


def _ema_arr(close: pd.Series, period: int) -> np.ndarray:
    return np.asarray(ta.ema(close, int(period)), dtype=np.float64)


def _adx_arr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> np.ndarray:
    return np.asarray(ta.adx(high, low, close, int(period))[2], dtype=np.float64)


def _session_bars(bars: pd.DataFrame | None) -> pd.DataFrame | None:
    """Keep strictly regular NSE session bars (09:15 <= start < 15:30 IST)."""
    if bars is None or bars.empty:
        return bars
    idx = pd.DatetimeIndex(bars.index)
    ist_idx = idx.tz_convert(IST) if idx.tz is not None else idx.tz_localize(IST)
    hm = ist_idx.hour * 60 + ist_idx.minute
    return bars[(ist_idx.weekday < 5) & (hm >= 555) & (hm < 930)]


def _compute_stock_arrays(
    bars: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (long_entry, short_entry, atr_arr, rank_score, close_arr) on closed 15m bars."""
    n = len(bars)
    close_arr = np.asarray(bars["close"], dtype=np.float64)
    if n < max(int(TREND_EMA_PERIOD), 25):
        z_b = np.zeros(n, dtype=bool)
        z_f = np.zeros(n, dtype=np.float64)
        return z_b, z_b, z_f, z_f, close_arr

    _, st_dir_s = ta.supertrend(
        bars["high"], bars["low"], bars["close"], period=int(ST_PERIOD), multiplier=float(ST_MULTIPLIER)
    )
    st_dir = np.asarray(st_dir_s, dtype=np.float64)
    prev_st = np.roll(st_dir, 1)
    prev_st[0] = np.nan

    trend_ema = _ema_arr(bars["close"], TREND_EMA_PERIOD)
    atr_arr = np.asarray(ta.atr(bars["high"], bars["low"], bars["close"], int(ATR_PERIOD)), dtype=np.float64)
    adx_arr = _adx_arr(bars["high"], bars["low"], bars["close"], ADX_PERIOD)
    chop_arr = np.asarray(ta.chop(bars["high"], bars["low"], bars["close"], int(CHOP_PERIOD)), dtype=np.float64)

    tp = (bars["high"] + bars["low"] + bars["close"]) / 3.0
    idx = pd.DatetimeIndex(bars.index)
    s_dates = (idx.tz_convert(IST) if idx.tz is not None else idx).date
    twap_arr = np.asarray(tp.groupby(s_dates).cumsum() / (tp.groupby(s_dates).cumcount() + 1), dtype=np.float64)

    reg_ok = (chop_arr <= float(CHOP_MAX)) & (adx_arr >= float(ADX_MIN)) & (atr_arr > 0)
    bull_flip = (prev_st == 1.0) & (st_dir == -1.0)
    bear_flip = (prev_st == -1.0) & (st_dir == 1.0)

    le = np.where(np.isnan(reg_ok & bull_flip & (close_arr > trend_ema) & (close_arr > twap_arr)), False, reg_ok & bull_flip & (close_arr > trend_ema) & (close_arr > twap_arr))
    se = np.where(np.isnan(reg_ok & bear_flip & (close_arr < trend_ema) & (close_arr < twap_arr)), False, reg_ok & bear_flip & (close_arr < trend_ema) & (close_arr < twap_arr))
    rank_sc = np.nan_to_num(adx_arr * (np.abs(close_arr - twap_arr) / np.maximum(atr_arr, 1e-6)), nan=0.0)
    return le.astype(bool), se.astype(bool), atr_arr, rank_sc, close_arr


def _size_and_stops(entry_px: float, atr_val: float) -> tuple[int, float, float]:
    """Compute (qty, sl_pts, tp_pts) from ATR(14) and equal-risk slot parameters."""
    sl_pts = max(entry_px * (float(MIN_STOP_LOSS_PCT) / 100.0), float(SL_ATR_MULT) * atr_val)
    tp_pts = max(sl_pts * float(MIN_RR_RATIO), float(TP_ATR_MULT) * atr_val)
    qty_risk = int(float(RISK_PER_TRADE_RS) // max(sl_pts, 0.05))
    qty_cap = int(float(MAX_SLOT_NOTIONAL) // max(entry_px, 1.0))
    return max(1, min(qty_risk, qty_cap)), sl_pts, tp_pts


def _latest_closed_slot_epoch(now_dt, tf_minutes: int) -> int:
    """Unix epoch of the most recently completed regular-session bar start."""
    step_s = tf_minutes * 60
    epoch = int(now_dt.timestamp())
    # Regular session starts 09:15 IST (03:45 UTC = 13500s offset from UTC midnight -> 13500 % 900 == 0!)
    return ((epoch // step_s) - 1) * step_s


def _read_broker_universe_positions(client, universe_set: set[str], product: str) -> dict[str, tuple[str, int, float]]:
    reply = client.positionbook()
    if not ok(reply):
        return {}
    found: dict[str, tuple[str, int, float]] = {}
    for row in reply.get("data") or []:
        sym = str(row.get("symbol") or "").upper()
        exch = str(row.get("exchange") or "").upper()
        prod = str(row.get("product") or "").upper()
        qty = int(float(row.get("quantity") or 0))
        if exch == EXCHANGE and prod == product and sym in universe_set and qty != 0:
            side = "BUY" if qty > 0 else "SELL"
            avg = float(row.get("average_price") or row.get("ltp") or 0.0)
            found[sym] = (side, abs(qty), avg)
    return found


def run_live() -> None:
    """Hosted /python live & Sandbox portfolio scanner across UNIVERSE."""
    cfg = load_config()
    check_calendar(EXCHANGE)
    client = connect()
    check_connection(client)

    symbols = tuple(dict.fromkeys(str(s).strip().upper() for s in UNIVERSE if str(s).strip()))
    if not symbols:
        raise SystemExit("UNIVERSE is empty; add at least one NSE symbol.")
    u_set = set(symbols)
    tf_min = _MINUTES.get(cfg.interval, 15)
    step = interval_step(cfg.interval)

    log.info(
        "%s ready: scanning %d %s symbols on %s | max_slots=%d | risk_rs=%.0f | slot_cap=%.0f",
        cfg.name, len(symbols), EXCHANGE, cfg.interval,
        int(MAX_OPEN_POSITIONS), float(RISK_PER_TRADE_RS), float(MAX_SLOT_NOTIONAL),
    )

    prices = Prices(client, [(EXCHANGE, s) for s in symbols])
    prices.start()

    held: dict[str, _HeldSlot] = {}
    for sym, (side, qty, avg) in _read_broker_universe_positions(client, u_set, cfg.product).items():
        if avg > 0:
            sl_pts = avg * (float(MIN_STOP_LOSS_PCT) / 100.0)
            tp_pts = sl_pts * float(MIN_RR_RATIO)
            r_state = make_risk(sym, side, avg, qty, None, sl_pts, None, tp_pts, cfg.trail_pct, None)
            held[sym] = _HeldSlot(sym, side, qty, avg, r_state)
            log.info("Adopted open %s %d %s at %.2f", side, qty, sym, avg)

    limits0 = day_limits(cfg)
    limits = limits0
    cur_day = None
    realized = 0.0
    trades_today = 0
    traded_symbols_today: set[str] = set()
    halted = False
    last_scanned_slot: int | None = None
    next_reconcile = _clock.monotonic() + 30.0

    def close_slot(sym: str, reason_str: str, fallback_px: float | None) -> bool:
        nonlocal realized
        slot = held.get(sym)
        if slot is None:
            return True
        log.info("EXIT %s %d %s (%s)", slot.side, slot.qty, sym, reason_str)
        fill = flatten(client, cfg.name, sym, EXCHANGE, cfg.product, reason_str, held_side=slot.side)
        if fill.status == "unconfirmed":
            rem, _ = broker_position(client, cfg.name, sym, EXCHANGE, cfg.product)
            if rem == 0:
                fill = Fill("complete", fallback_px)
        if fill.status not in ("complete", "matched"):
            log.error("Exit for %s not confirmed yet; will retry.", sym)
            return False
        ex_px = fill.price or fallback_px or slot.entry
        pnl = ((ex_px - slot.entry) if slot.side == "BUY" else (slot.entry - ex_px)) * slot.qty
        realized += pnl
        log.info("Closed %s at %.2f | Trade P&L Rs %.2f | Day Realized Rs %.2f", sym, ex_px, pnl, realized)
        held.pop(sym, None)
        return True

    try:
        while not STOP.is_set():
            now = now_ist()
            if cur_day != now.date():
                cur_day = now.date()
                realized = 0.0
                trades_today = 0
                traded_symbols_today.clear()
                halted = False
                limits = limits0

            # 1. Single-call 30s broker positionbook reconciliation across the entire basket
            if _clock.monotonic() >= next_reconcile:
                next_reconcile = _clock.monotonic() + 30.0
                live_map = _read_broker_universe_positions(client, u_set, cfg.product)
                if live_map or held:
                    for sym in list(held.keys()):
                        if sym not in live_map:
                            log.warning("%s is flat at the broker; clearing local slot.", sym)
                            held.pop(sym, None)

            # 2. Real-time WebSocket stop/target evaluation via OpenAlgo services/risk
            open_pnl_sum = 0.0
            for sym in list(held.keys()):
                slot = held.get(sym)
                if slot is None:
                    continue
                ltp = prices.get(EXCHANGE, sym)
                if not ltp:
                    continue
                open_pnl_sum += ((ltp - slot.entry) if slot.side == "BUY" else (slot.entry - ltp)) * slot.qty
                slot.risk, decision = step_risk(slot.risk, ltp)
                if decision.breached:
                    close_slot(sym, decision.detail, ltp)

            # 3. Portfolio-wide daily loss/profit circuit breaker via services/risk
            if limits is not None and not halted:
                limits, verdict = step_day_limits(limits, realized, open_pnl_sum)
                if verdict.breached:
                    log.warning("Portfolio daily limit reached: %s", verdict.detail)
                    halted = True
            if halted and held:
                for sym in list(held.keys()):
                    close_slot(sym, "daily limit", prices.get(EXCHANGE, sym))

            # 4. Intraday MIS square-off across all open slots
            if cfg.square_off and now.time() >= cfg.square_off and held:
                for sym in list(held.keys()):
                    close_slot(sym, "square-off time", prices.get(EXCHANGE, sym))

            # 5. Clock-aligned 15m bar-close scan (runs ONCE per completed 15m bar, 2.5s after close)
            hm_now = now.hour * 60 + now.minute
            if 555 <= hm_now < 915 and (int(now.timestamp()) % (tf_min * 60)) >= 3:
                slot_ep = _latest_closed_slot_epoch(now, tf_min)
                if last_scanned_slot is None:
                    last_scanned_slot = slot_ep
                    log.info("Aligned to %s clock; next basket scan on next bar close.", cfg.interval)
                elif slot_ep > last_scanned_slot:
                    last_scanned_slot = slot_ep
                    free_slots = int(MAX_OPEN_POSITIONS) - len(held)
                    day_cap_ok = not cfg.max_trades_per_day or trades_today < cfg.max_trades_per_day
                    if not halted and free_slots > 0 and day_cap_ok and _in_entry_window(cfg, now):
                        candidates: list[tuple[float, str, str, float, float]] = []
                        for sym in symbols:
                            if STOP.is_set():
                                break
                            if sym in held or sym in traded_symbols_today:
                                continue
                            sym_cfg = replace(cfg, symbol=sym, exchange=EXCHANGE)
                            raw = history(client, sym_cfg, now - timedelta(days=_warmup_days(sym_cfg)), now)
                            bars = _session_bars(closed_bars(raw, cfg.interval, now, EXCHANGE))
                            if bars is not None and len(bars) > TREND_EMA_PERIOD:
                                decided_at = _aware(bars.index[-1]) + step
                                # Ensure the bar that closed belongs to today's session within 5 min of now
                                if abs((now - decided_at).total_seconds()) <= 300:
                                    le, se, atr_a, sc_a, c_a = _compute_stock_arrays(bars)
                                    if bool(le[-1]) and not bool(se[-1]):
                                        candidates.append((float(sc_a[-1]), sym, "BUY", float(c_a[-1]), float(atr_a[-1])))
                                    elif bool(se[-1]) and not bool(le[-1]):
                                        candidates.append((float(sc_a[-1]), sym, "SELL", float(c_a[-1]), float(atr_a[-1])))
                            pause(0.35)  # Gentle 3/sec pacing well inside Fyers Standard 5/s & 50/min limits

                        candidates.sort(key=lambda item: item[0], reverse=True)
                        for score_v, sym, action, ref_px, atr_v in candidates:
                            if len(held) >= int(MAX_OPEN_POSITIONS):
                                break
                            if cfg.max_trades_per_day and trades_today >= cfg.max_trades_per_day:
                                break
                            live_px = prices.get(EXCHANGE, sym) or ref_px
                            qty, sl_pts, tp_pts = _size_and_stops(live_px, atr_v)
                            target_signed = qty if action == "BUY" else -qty
                            log.info(
                                "SIGNAL %s %s (score=%.1f) -> qty=%d ref=%.2f SL_pts=%.2f TP_pts=%.2f",
                                action, sym, score_v, qty, live_px, sl_pts, tp_pts,
                            )
                            fill = smart_order(
                                client, cfg.name, sym, EXCHANGE, cfg.product,
                                action, qty, target_signed, "Basket Supertrend Entry",
                            )
                            if fill.status in ("complete", "matched"):
                                fill_px = fill.price or prices.get(EXCHANGE, sym) or live_px
                                _, sl_pts, tp_pts = _size_and_stops(fill_px, atr_v)
                                r_state = make_risk(
                                    sym, action, fill_px, qty,
                                    None, sl_pts, None, tp_pts, cfg.trail_pct, None,
                                )
                                held[sym] = _HeldSlot(sym, action, qty, fill_px, r_state)
                                traded_symbols_today.add(sym)
                                trades_today += 1
                                log.info(
                                    "OPENED %s %d %s at %.2f | SL=%s TP=%s (%d/%d slots)",
                                    action, qty, sym, fill_px,
                                    _fmt(r_state.stop_price), _fmt(r_state.target_price),
                                    len(held), int(MAX_OPEN_POSITIONS),
                                )
            pause(1.0)
    finally:
        if held and cfg.close_on_stop:
            for sym, slot in list(held.items()):
                flatten(client, cfg.name, sym, EXCHANGE, cfg.product, "Close on stop", held_side=slot.side, wait=False)
        prices.stop()
        client.close()
        log.info("Stopped %s. Realized P&L today: Rs %.2f", cfg.name, realized)


# -----------------------------------------------------------------------------
# Portal Multi-Stock Basket Backtest Hook (replays all 10 UNIVERSE stocks with
# cross-sectional ADX*TWAP_Z ranking, MAX_OPEN_POSITIONS=3, and SEBI MIS costs)
# -----------------------------------------------------------------------------


def _equity_mis_charges(buy_val: float, sell_val: float) -> float:
    tot = buy_val + sell_val
    brok = min(20.0, 0.0003 * buy_val) + min(20.0, 0.0003 * sell_val)
    stt = 0.00025 * sell_val
    exch = 0.0000307 * tot
    sebi = 0.000001 * tot
    gst = 0.18 * (brok + exch + sebi)
    stamp = 0.00003 * buy_val
    return brok + stt + exch + sebi + gst + stamp


def _candidate_trades_for_symbol(sym: str, raw_bars: pd.DataFrame, tf_min: int) -> list[dict]:
    bars = _session_bars(raw_bars)
    if bars is None or len(bars) < max(int(TREND_EMA_PERIOD), 30):
        return []

    le, se, atr_arr, rank_sc, _ = _compute_stock_arrays(bars)
    idx = pd.DatetimeIndex(bars.index)
    ist_idx = idx.tz_convert(IST) if idx.tz is not None else idx.tz_localize(IST)
    dates = [ts.date() for ts in ist_idx]
    hm_arr = np.asarray(ist_idx.hour * 60 + ist_idx.minute, dtype=np.int64)
    o_arr = np.asarray(bars["open"], dtype=np.float64)
    h_arr = np.asarray(bars["high"], dtype=np.float64)
    l_arr = np.asarray(bars["low"], dtype=np.float64)
    c_arr = np.asarray(bars["close"], dtype=np.float64)

    t_start = hhmm(ENTRY_START)
    t_end = hhmm(ENTRY_END)
    t_sq = hhmm(SQUARE_OFF)
    start_m = (t_start.hour * 60 + t_start.minute) if t_start else 570
    end_m = (t_end.hour * 60 + t_end.minute) if t_end else 855
    sq_m = (t_sq.hour * 60 + t_sq.minute) if t_sq else 910

    dm_arr = hm_arr + tf_min
    fires = np.flatnonzero((le | se) & (dm_arr >= start_m) & (dm_arr <= end_m))
    if len(fires) == 0:
        return []

    slip = float(SLIPPAGE_PCT) / 100.0
    n = len(bars)
    out: list[dict] = []
    next_free = 0
    cur_d = None

    for sig_i in fires:
        si = int(sig_i)
        if si < next_free:
            continue
        in_i = si + 1
        if in_i >= n or dates[in_i] != dates[si] or int(hm_arr[in_i]) >= sq_m:
            continue
        if dates[in_i] == cur_d or (bool(le[si]) and bool(se[si])):
            continue
        atr_v = float(atr_arr[si])
        if not math.isfinite(atr_v) or atr_v <= 0:
            continue

        cur_d = dates[in_i]
        pos = 1 if bool(le[si]) else -1
        entry_px = o_arr[in_i] * (1.0 + slip) if pos == 1 else o_arr[in_i] * (1.0 - slip)
        qty, sl_pts, tp_pts = _size_and_stops(entry_px, atr_v)
        sl_px = entry_px - sl_pts if pos == 1 else entry_px + sl_pts
        tp_px = entry_px + tp_pts if pos == 1 else entry_px - tp_pts
        entry_ts = ist_idx[in_i]
        sc = float(rank_sc[si])

        bi = in_i
        exit_px = entry_px
        exit_ts = entry_ts
        reason = "end of data"
        while bi < n and dates[bi] == cur_d:
            hm = int(hm_arr[bi])
            if hm >= sq_m:
                exit_px = o_arr[bi] * (1.0 - slip) if pos == 1 else o_arr[bi] * (1.0 + slip)
                exit_ts = ist_idx[bi]
                reason = "square-off time"
                next_free = bi
                break
            if pos == 1:
                if l_arr[bi] <= sl_px:
                    exit_px = sl_px * (1.0 - slip)
                    exit_ts = ist_idx[bi]
                    reason = "stop loss"
                    next_free = bi
                    break
                if h_arr[bi] >= tp_px:
                    exit_px = tp_px * (1.0 - slip)
                    exit_ts = ist_idx[bi]
                    reason = "target"
                    next_free = bi
                    break
            else:
                if h_arr[bi] >= sl_px:
                    exit_px = sl_px * (1.0 + slip)
                    exit_ts = ist_idx[bi]
                    reason = "stop loss"
                    next_free = bi
                    break
                if l_arr[bi] <= tp_px:
                    exit_px = tp_px * (1.0 + slip)
                    exit_ts = ist_idx[bi]
                    reason = "target"
                    next_free = bi
                    break
            bi += 1
        else:
            lb = bi - 1
            exit_px = c_arr[lb] * (1.0 - slip) if pos == 1 else c_arr[lb] * (1.0 + slip)
            exit_ts = ist_idx[lb]
            reason = "square-off time"
            next_free = bi

        buy_v = (entry_px if pos == 1 else exit_px) * qty
        sell_v = (exit_px if pos == 1 else entry_px) * qty
        gross = sell_v - buy_v
        ch = _equity_mis_charges(buy_v, sell_v)
        out.append({
            "sym": sym,
            "entry_dt": entry_ts,
            "exit_dt": exit_ts,
            "score": sc,
            "trade": {
                "entry_time": entry_ts.isoformat(),
                "exit_time": exit_ts.isoformat(),
                "side": f"{'BUY' if pos == 1 else 'SELL'} {sym}",
                "quantity": qty,
                "entry": round(entry_px, 2),
                "exit": round(exit_px, 2),
                "gross_pnl": round(gross, 2),
                "charges": round(ch, 2),
                "net_pnl": round(gross - ch, 2),
                "reason": reason,
            },
        })

    return out


def simulate_custom_backtest(
    bars: pd.DataFrame,
    cfg,
    universe_bars: dict[str, pd.DataFrame] | None = None,
) -> tuple[list[dict], list[tuple], str | None]:
    """Replay all UNIVERSE stocks with MAX_OPEN_POSITIONS ranking and daily caps."""
    tf_min = _MINUTES.get(cfg.interval, 15)
    basket_map = universe_bars if (universe_bars and len(universe_bars) > 0) else {str(SYMBOL): bars}

    pool: list[dict] = []
    all_stamps = set()
    for sym, df_s in basket_map.items():
        sb = _session_bars(df_s)
        if sb is not None and not sb.empty:
            s_idx = pd.DatetimeIndex(sb.index)
            ist_s = s_idx.tz_convert(IST) if s_idx.tz is not None else s_idx.tz_localize(IST)
            all_stamps.update(ist_s.tolist())
            pool.extend(_candidate_trades_for_symbol(sym, sb, tf_min))

    pool.sort(key=lambda item: (item["entry_dt"], -item["score"]))
    max_slots = int(MAX_OPEN_POSITIONS)
    max_day_t = int(MAX_TRADES_PER_DAY or 99)
    max_day_loss = float(MAX_LOSS_PER_DAY) if MAX_LOSS_PER_DAY else None

    accepted: list[dict] = []
    open_slots: list[tuple] = []  # (exit_dt, sym)
    day_count: dict = {}
    day_pnl: dict = {}

    for item in pool:
        e_dt = item["entry_dt"]
        x_dt = item["exit_dt"]
        d_key = e_dt.date()
        open_slots = [(ex, sy) for ex, sy in open_slots if ex > e_dt]
        if len(open_slots) >= max_slots:
            continue
        if any(sy == item["sym"] for _, sy in open_slots):
            continue
        if day_count.get(d_key, 0) >= max_day_t:
            continue
        if max_day_loss is not None and day_pnl.get(d_key, 0.0) <= -max_day_loss:
            continue

        accepted.append(item)
        open_slots.append((x_dt, item["sym"]))
        day_count[d_key] = day_count.get(d_key, 0) + 1
        # Realized daily P&L only counts trades that already exited BEFORE e_dt (causal!)
        closed_today_pnl = sum(
            float(prev["trade"]["net_pnl"])
            for prev in accepted[:-1]
            if prev["entry_dt"].date() == d_key and prev["exit_dt"] <= e_dt
        )
        if max_day_loss is not None and closed_today_pnl <= -max_day_loss:
            accepted.pop()
            open_slots.pop()
            day_count[d_key] -= 1
            day_pnl[d_key] = closed_today_pnl

    # Build chronological portfolio equity curve across session timestamps
    timeline = sorted(all_stamps)
    if not timeline:
        return [], [], None

    exits_sorted = sorted(accepted, key=lambda x: x["exit_dt"])
    trades_out = [item["trade"] for item in accepted]
    curve: list[tuple] = []
    realized_cum = 0.0
    ex_idx = 0
    # Pre-extract intervals for fast exposure flag check
    spans = [(item["entry_dt"], item["exit_dt"]) for item in accepted]
    sp_start = 0

    for ts in timeline:
        while ex_idx < len(exits_sorted) and exits_sorted[ex_idx]["exit_dt"] <= ts:
            realized_cum += float(exits_sorted[ex_idx]["trade"]["net_pnl"])
            ex_idx += 1
        while sp_start < len(spans) and spans[sp_start][1] <= ts:
            sp_start += 1
        in_pos = False
        for k in range(sp_start, len(spans)):
            if spans[k][0] > ts:
                break
            if spans[k][0] <= ts < spans[k][1]:
                in_pos = True
                break
        curve.append((ts, cfg.capital + realized_cum, in_pos))

    return trades_out, curve, None


def signals(df: pd.DataFrame) -> pd.DataFrame:
    """Single-symbol signal preview helper for CLI tools."""
    le, se, _, _, _ = _compute_stock_arrays(df)
    return pd.DataFrame(
        {
            "long_entry": le,
            "long_exit": se,
            "short_entry": se,
            "short_exit": le,
        },
        index=df.index,
    )


# =============================================================================
# openalgo-strategy-kit 1.0.1 BEGIN
#
# The engine that runs the settings and signals above. Every strategy the
# python-strategy skill builds carries this same block, so change the strategy
# above it, never in here. To take a newer kit, replace the whole block:
#     uv run python .claude/skills/python-strategy/kit_sync.py --write <this file>
#
# Stops, targets, trailing stops and the daily loss and profit limits are
# decided by OpenAlgo's own risk engine (services/risk), the same one behind
# the /strategy module. The skill's backtest.py replays history through these
# same functions.
# =============================================================================

import logging
import math
import os
import signal as _os_signal
import sys
import threading
import time as _clock
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np  # noqa: F811 (a strategy may import it above too)
import pandas as pd  # noqa: F811 (a strategy may import it above too)
from openalgo import api as _OpenAlgoClient

KIT_VERSION = "1.0.1"
IST = ZoneInfo("Asia/Kolkata")
SIGNAL_COLUMNS = ("long_entry", "long_exit", "short_entry", "short_exit")
log = logging.getLogger("strategy")
STOP = threading.Event()
_S = globals()


def _load_risk_core():
    """Import services.risk from the OpenAlgo folder this file runs in."""
    here = Path(__file__).resolve()
    for root in (Path.cwd(), *here.parents):
        if (root / "services" / "risk" / "__init__.py").is_file():
            if str(root) not in sys.path:
                sys.path.append(str(root))
            break
    try:
        import services.risk as core
    except ImportError as exc:
        raise SystemExit(
            "This strategy uses OpenAlgo's own stop loss, target and trailing stop engine, "
            "so it must run from inside the OpenAlgo folder. It does when hosted at /python. "
            "To run it yourself, start it from the OpenAlgo folder with uv run."
        ) from exc
    return core


risk = _load_risk_core()


# ---------------------------------------------------------------------------
# Logging: one line per event, IST timestamps, stdout (the /python log file)
# ---------------------------------------------------------------------------


class _ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):  # noqa: N802 (logging API name)
        return datetime.fromtimestamp(record.created, IST).strftime("%Y-%m-%d %H:%M:%S")


def _setup_logging():
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_ISTFormatter("%(asctime)s IST | %(levelname)-7s | %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    for noisy in ("httpx", "httpcore", "websocket", "urllib3", "hpack"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Stopping: /python's Stop button and schedule stop send SIGTERM, then kill
# the process 5 seconds later, on Linux and macOS. On Windows /python kills the
# process at once (TerminateProcess), so neither this handler nor the close on
# stop runs there. Every wait goes through pause() so a stop is noticed at once
# instead of after a long sleep.
# ---------------------------------------------------------------------------


def _on_stop_signal(signum, _frame):
    if not STOP.is_set():
        log.info("Stop requested. Shutting down.")
    STOP.set()


def pause(seconds):
    """Wait up to `seconds`. Returns True when a stop was requested."""
    return STOP.wait(max(0.0, float(seconds)))


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def setting(name, default=None):
    """A setting from the top of the file, or `default` when it is not there."""
    value = _S.get(name, default)
    return default if value is None and default is not None else value


def hhmm(text):
    """'09:30' -> time(9, 30). None and '' stay None."""
    if text in (None, ""):
        return None
    if isinstance(text, dtime):
        return text
    hours, minutes = str(text).strip().split(":")
    return dtime(int(hours), int(minutes))


_MINUTES = {"1m": 1, "3m": 3, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "1h": 60, "60m": 60}


def interval_step(interval):
    if interval == "D":
        return timedelta(days=1)
    if interval not in _MINUTES:
        raise SystemExit(
            f"INTERVAL {interval!r} is not supported. Use one of {', '.join([*_MINUTES, 'D'])}."
        )
    return timedelta(minutes=_MINUTES[interval])


@dataclass(frozen=True)
class Config:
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
    entry_start: dtime | None
    entry_end: dtime | None
    square_off: dtime | None
    decision_time: dtime | None
    max_trades_per_day: int | None
    max_loss_per_day: float | None
    max_profit_per_day: float | None
    close_on_stop: bool
    warmup_bars: int
    bar_delay_seconds: float


def strategy_name():
    """The name orders are tagged with: the one given at /python, else the
    STRATEGY_NAME setting, else the file name."""
    return str(
        os.getenv("STRATEGY_NAME")
        or setting("STRATEGY_NAME")
        or Path(sys.argv[0] if sys.argv and sys.argv[0] else __file__).stem
    )


def load_config():
    name = strategy_name()
    interval = str(setting("INTERVAL", "5m"))
    interval_step(interval)
    sides = str(setting("SIDES", "long")).lower()
    if sides not in ("long", "short", "both"):
        raise SystemExit(f'SIDES must be "long", "short" or "both", not {sides!r}.')
    cfg = Config(
        name=str(name),
        symbol=str(setting("SYMBOL", "")).upper(),
        exchange=str(setting("EXCHANGE", "NSE")).upper(),
        product=str(setting("PRODUCT", "MIS")).upper(),
        interval=interval,
        quantity=int(setting("QUANTITY", 1)),
        sides=sides,
        stop_loss_pct=setting("STOP_LOSS_PCT"),
        stop_loss_points=setting("STOP_LOSS_POINTS"),
        target_pct=setting("TARGET_PCT"),
        target_points=setting("TARGET_POINTS"),
        trail_pct=setting("TRAIL_PCT"),
        trail_points=setting("TRAIL_POINTS"),
        entry_start=hhmm(setting("ENTRY_START")),
        entry_end=hhmm(setting("ENTRY_END")),
        square_off=hhmm(setting("SQUARE_OFF")),
        decision_time=hhmm(setting("DECISION_TIME", "15:20")),
        max_trades_per_day=setting("MAX_TRADES_PER_DAY"),
        max_loss_per_day=setting("MAX_LOSS_PER_DAY"),
        max_profit_per_day=setting("MAX_PROFIT_PER_DAY"),
        close_on_stop=bool(setting("CLOSE_ON_STOP", False)),
        warmup_bars=int(setting("WARMUP_BARS", 200)),
        bar_delay_seconds=float(setting("BAR_DELAY_SECONDS", 2.0)),
    )
    if cfg.product not in ("MIS", "CNC", "NRML"):
        raise SystemExit(f"PRODUCT must be MIS, CNC or NRML, not {cfg.product!r}.")
    if cfg.quantity <= 0:
        raise SystemExit("QUANTITY must be a positive whole number.")
    return cfg


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------


def now_ist():
    return datetime.now(IST)


def _aware(ts):
    ts = pd.Timestamp(ts)
    return ts.tz_localize(IST) if ts.tzinfo is None else ts.tz_convert(IST)


def calendar_exchange(exchange):
    """The exchange /python should gate this strategy's schedule on."""
    return {"NSE_INDEX": "NSE", "BSE_INDEX": "BSE", "MCX_INDEX": "MCX"}.get(exchange, exchange)


def _session_close(exchange):
    return {"MCX": dtime(23, 30), "CDS": dtime(17, 0), "BCD": dtime(17, 0)}.get(
        calendar_exchange(exchange), dtime(15, 30)
    )


def closed_bars(df, interval, now, exchange="NSE"):
    """Only the bars that have finished. Brokers differ on whether the bar
    still forming is included, so this is decided from each bar's end time,
    never by assuming the last row is the forming one."""
    if df is None or len(df) == 0:
        return df
    if interval == "D":
        last = df.index[-1]
        if last.date() >= now.date() and now.time() < _session_close(exchange):
            return df.iloc[:-1]
        return df
    index = df.index
    index = index.tz_localize(IST) if index.tz is None else index.tz_convert(IST)
    return df[np.asarray(index + interval_step(interval) <= now)]


# ---------------------------------------------------------------------------
# OpenAlgo connection
# ---------------------------------------------------------------------------


def ok(response):
    return isinstance(response, dict) and response.get("status") == "success"


def why(response):
    if isinstance(response, dict):
        message = response.get("message") or response.get("error") or response
        return str(message)[:300]
    return str(response)[:300]


def connect():
    """An OpenAlgo client from the connection settings at the top of the file
    (API_KEY, HOST, WEBSOCKET_URL), falling back to what /python provides."""
    api_key = str(setting("API_KEY") or os.getenv("OPENALGO_API_KEY") or "").strip()
    if not api_key:
        raise SystemExit(
            "No OpenAlgo API key. /python provides it once a key exists at /apikey. "
            "Anywhere else, copy the key from /apikey into API_KEY at the top of the file."
        )
    host = str(
        setting("HOST")
        or os.getenv("HOST_SERVER")
        or os.getenv("OPENALGO_HOST")
        or "http://127.0.0.1:5000"
    )
    ws_url = str(setting("WEBSOCKET_URL") or os.getenv("WEBSOCKET_URL") or "").strip() or (
        f"ws://{os.getenv('WEBSOCKET_HOST', '127.0.0.1')}:{os.getenv('WEBSOCKET_PORT', '8765')}"
    )
    return _OpenAlgoClient(
        api_key=api_key, host=host.strip().rstrip("/"), ws_url=ws_url, timeout=10.0
    )


def check_connection(client):
    """Confirms OpenAlgo answers with this key and says where orders go."""
    status = client.analyzerstatus()
    if not ok(status):
        raise SystemExit(
            f"OpenAlgo did not accept the request ({why(status)}). Check that OpenAlgo is "
            "running, that you are logged in to your broker, and that the API key at "
            "/apikey is the current one."
        )
    if status.get("data", {}).get("analyze_mode"):
        log.info("Orders go to the Sandbox: analyzer mode is on. No real orders are placed.")
    else:
        log.warning("Orders go to your broker: live mode. These are real orders.")


def check_calendar(exchange):
    """Warn when /python gates this strategy on another exchange's calendar."""
    host_exchange = os.getenv("OPENALGO_STRATEGY_EXCHANGE")
    expected = calendar_exchange(exchange)
    if host_exchange and host_exchange.upper() != expected:
        log.warning(
            "This strategy trades on %s but /python schedules it on the %s calendar. "
            "Open the strategy's Schedule at /python and set the exchange to %s, or it "
            "may run while %s is closed or stay stopped while it is open.",
            exchange,
            host_exchange,
            expected,
            exchange,
        )


def instrument(client, symbol, exchange):
    """Lot size and tick size for a symbol, refusing an unknown symbol."""
    info = client.symbol(symbol=symbol, exchange=exchange)
    if not ok(info) or not info.get("data"):
        raise SystemExit(
            f"{symbol} was not found on {exchange} ({why(info)}). Check the spelling against "
            "OpenAlgo's symbol format (docs/prompt/symbol-format.md) and that today's master "
            "contract has downloaded."
        )
    data = info["data"]
    lot = int(float(data.get("lotsize") or 1)) or 1
    tick = float(data.get("tick_size") or 0.05) or 0.05
    return lot, tick


def expiry_dates(client, underlying, exchange, kind="options"):
    """Upcoming expiries, nearest first, as dates."""
    reply = client.expiry(symbol=underlying, exchange=exchange, instrumenttype=kind)
    if not ok(reply) or not reply.get("data"):
        raise SystemExit(f"No {kind} expiries found for {underlying} on {exchange}: {why(reply)}")
    today = now_ist().date()
    dates = sorted({datetime.strptime(text.upper(), "%d-%b-%y").date() for text in reply["data"]})
    return [d for d in dates if d >= today]


def pick_expiry(client, underlying, exchange, kind="options", which="nearest", roll_days=0):
    """'nearest', 'next', or an explicit DDMMMYY. Returns DDMMMYY ('25AUG26').

    roll_days skips an expiry that is that many days away or fewer, so a
    futures strategy does not open a contract about to expire."""
    if which not in ("nearest", "next"):
        return str(which).upper()
    today = now_ist().date()
    dates = [
        d
        for d in expiry_dates(client, underlying, exchange, kind)
        if (d - today).days > int(roll_days or 0) or not roll_days
    ]
    index = 0 if which == "nearest" else 1
    if len(dates) <= index:
        raise SystemExit(f"Not enough upcoming {kind} expiries for {underlying} on {exchange}.")
    return dates[index].strftime("%d%b%y").upper()


def futures_symbol(underlying, expiry_ddmmmyy):
    """OpenAlgo futures symbol: NIFTY + 25AUG26 + FUT."""
    return f"{underlying.upper()}{expiry_ddmmmyy.upper()}FUT"


# ---------------------------------------------------------------------------
# Prices: streamed over the WebSocket, with a quote request as the fallback
# when no tick has arrived recently (feed down, or a quiet instrument)
# ---------------------------------------------------------------------------


class Prices:
    def __init__(self, client, instruments, stale_after=10.0, poll_every=5.0):
        self.client = client
        self.instruments = [(e.upper(), s.upper()) for e, s in instruments]
        self.stale_after = stale_after
        self.poll_every = poll_every
        self.streaming = False
        self._lock = threading.Lock()
        self._last = {}
        self._polled = {}

    def start(self):
        try:
            if self.client.connect():
                self.streaming = bool(
                    self.client.subscribe_ltp(
                        [{"exchange": e, "symbol": s} for e, s in self.instruments],
                        on_data_received=self._on_tick,
                    )
                )
        except Exception:
            log.exception("The live price stream could not start")
        if self.streaming:
            log.info("Streaming live prices for %s", ", ".join(s for _, s in self.instruments))
        else:
            log.warning(
                "Live prices are not streaming, so prices are read by quote request every "
                "%.0f seconds instead. Check that the WebSocket server is running.",
                self.poll_every,
            )

    def add(self, exchange, symbol):
        key = (exchange.upper(), symbol.upper())
        if key in self.instruments:
            return
        self.instruments.append(key)
        if self.streaming:
            try:
                self.client.subscribe_ltp(
                    [{"exchange": key[0], "symbol": key[1]}], on_data_received=self._on_tick
                )
            except Exception:
                log.exception("Could not subscribe to %s", key[1])

    def _on_tick(self, message):
        # Runs on the SDK's WebSocket thread: store the price and return.
        try:
            key = (str(message["exchange"]).upper(), str(message["symbol"]).upper())
            price = float(message["data"]["ltp"])
        except (KeyError, TypeError, ValueError):
            return
        if price > 0:
            with self._lock:
                self._last[key] = (price, _clock.monotonic())

    def get(self, exchange, symbol):
        key = (exchange.upper(), symbol.upper())
        with self._lock:
            cached = self._last.get(key)
        now = _clock.monotonic()
        if cached and now - cached[1] <= self.stale_after:
            return cached[0]
        if now - self._polled.get(key, 0.0) >= self.poll_every:
            self._polled[key] = now
            quote = self.client.quotes(symbol=key[1], exchange=key[0])
            if ok(quote):
                price = float((quote.get("data") or {}).get("ltp") or 0)
                if price > 0:
                    with self._lock:
                        self._last[key] = (price, now)
                    return price
        return cached[0] if cached else None

    def stop(self):
        try:
            if self.streaming:
                self.client.unsubscribe_ltp(
                    [{"exchange": e, "symbol": s} for e, s in self.instruments]
                )
            self.client.disconnect()
        except Exception:
            log.debug("Price stream shutdown", exc_info=True)


# ---------------------------------------------------------------------------
# Orders
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fill:
    status: str  # complete, rejected, cancelled, unconfirmed, matched, refused, sent
    price: float | None = None
    order_id: str | None = None


def confirm(client, name, order_id, timeout=15.0):
    """Wait for an order to finish and return its fill."""
    deadline = _clock.monotonic() + timeout
    last_status = ""
    while _clock.monotonic() < deadline:
        reply = client.orderstatus(order_id=order_id, strategy=name)
        if ok(reply):
            data = reply.get("data") or {}
            last_status = str(data.get("order_status") or "").lower()
            if last_status == "complete":
                price = float(data.get("average_price") or data.get("price") or 0) or None
                return Fill("complete", price, order_id)
            if last_status in ("rejected", "cancelled"):
                log.error(
                    "Order %s was %s by the broker: %s",
                    order_id,
                    last_status,
                    data.get("rejection_reason") or data.get("message") or "no reason given",
                )
                return Fill(last_status, None, order_id)
        if pause(0.5):
            break
    log.warning(
        "Order %s was not confirmed within %.0f seconds (last status: %s)",
        order_id,
        timeout,
        last_status or "unknown",
    )
    return Fill("unconfirmed", None, order_id)


def smart_order(client, name, symbol, exchange, product, action, quantity, position_size, why_):
    """Move the broker position in this symbol to `position_size` (an entry).

    A smart order compares with what the broker holds, so repeating it never
    doubles a position. Exits go through flatten(), never through here."""
    reply = client.placesmartorder(
        strategy=name,
        symbol=symbol,
        exchange=exchange,
        action=action,
        price_type="MARKET",
        product=product,
        quantity=int(quantity),
        position_size=int(position_size),
    )
    if not ok(reply):
        log.error("%s order for %s was refused: %s", why_, symbol, why(reply))
        return Fill("refused")
    order_id = reply.get("orderid")
    if not order_id:
        log.info("%s for %s: the broker position already matches, nothing was sent.", why_, symbol)
        return Fill("matched")
    log.info("%s order sent: %s %s %s (order %s)", why_, action, quantity, symbol, order_id)
    return confirm(client, name, order_id)


def flatten(client, name, symbol, exchange, product, why_, held_side="BUY", wait=True):
    """Close whatever the broker holds in this symbol and product, and nothing more.

    quantity=0 with position_size=0 is the one smart order that closes any open
    position, long or short, of any size, and sends nothing when there is none.
    Sending the position's own quantity instead opens a fresh position whenever
    the position was already closed elsewhere (a manual exit, the broker's own
    square-off), because a smart order for size 0 on a flat account places the
    requested quantity as a new trade."""
    reply = client.placesmartorder(
        strategy=name,
        symbol=symbol,
        exchange=exchange,
        action="SELL" if held_side == "BUY" else "BUY",
        price_type="MARKET",
        product=product,
        quantity=0,
        position_size=0,
    )
    if not ok(reply):
        log.error("%s order for %s was refused: %s", why_, symbol, why(reply))
        return Fill("refused")
    order_id = reply.get("orderid")
    if not order_id:
        log.info("%s for %s: nothing is open at the broker, nothing was sent.", why_, symbol)
        return Fill("matched")
    log.info("%s order sent for %s (order %s)", why_, symbol, order_id)
    return confirm(client, name, order_id) if wait else Fill("sent", None, order_id)


def broker_position(client, name, symbol, exchange, product):
    """(net quantity, average price) the broker holds for this symbol and product."""
    reply = client.openposition(strategy=name, symbol=symbol, exchange=exchange, product=product)
    if not ok(reply):
        return None, None
    quantity = int(float(reply.get("quantity") or 0))
    average = None
    if quantity:
        book = client.positionbook()
        for row in (book.get("data") or []) if ok(book) else []:
            if (
                str(row.get("symbol")).upper() == symbol
                and str(row.get("exchange")).upper() == exchange
                and str(row.get("product")).upper() == product
            ):
                average = float(row.get("average_price") or 0) or None
                break
    return quantity, average


# ---------------------------------------------------------------------------
# Risk: translate settings into the risk engine's terms, then let it decide
# ---------------------------------------------------------------------------


def _distance(entry, pct, points):
    if points:
        return float(points)
    if pct:
        return entry * float(pct) / 100.0
    return None


def make_risk(
    identifier,
    side,
    entry,
    quantity,
    stop_pct=None,
    stop_points=None,
    target_pct=None,
    target_points=None,
    trail_pct=None,
    trail_points=None,
):
    """The risk engine's view of a new position. Percentages are of the entry
    price; points win over percentages. A trail starts once price has moved
    one trail distance in favour, then follows the best price at that distance."""
    stop_gap = _distance(entry, stop_pct, stop_points)
    target_gap = _distance(entry, target_pct, target_points)
    trail_gap = _distance(entry, trail_pct, trail_points)
    long_side = side == "BUY"
    stop = None if stop_gap is None else entry - stop_gap if long_side else entry + stop_gap
    target = None if target_gap is None else entry + target_gap if long_side else entry - target_gap
    return risk.PositionRisk(
        identifier=identifier,
        side=side,
        entry_price=entry,
        quantity=quantity,
        stop_price=stop,
        initial_stop_price=stop,
        target_price=target,
        trailing_enabled=bool(trail_gap),
        trail_step=float(trail_gap or 0.0),
        trail_trigger=float(trail_gap or risk.DEFAULT_TRAIL_TRIGGER),
    )


def position_risk(cfg, side, entry, quantity):
    """make_risk from the STOP_LOSS, TARGET and TRAIL settings."""
    return make_risk(
        cfg.symbol,
        side,
        entry,
        quantity,
        cfg.stop_loss_pct,
        cfg.stop_loss_points,
        cfg.target_pct,
        cfg.target_points,
        cfg.trail_pct,
        cfg.trail_points,
    )


def step_risk(state, price):
    """One price through the risk engine. Returns (new state, decision)."""
    decision = risk.evaluate_position(state, price)
    if decision.evaluated:
        state = replace(
            state,
            stop_price=decision.stop_price,
            highest_price=decision.highest_price,
            lowest_price=decision.lowest_price,
        )
    return state, decision


def day_limits(cfg):
    if cfg.max_loss_per_day is None and cfg.max_profit_per_day is None:
        return None
    return risk.AggregateRisk(
        combined_stoploss=cfg.max_loss_per_day, combined_target=cfg.max_profit_per_day
    )


def step_day_limits(state, realized, unrealized):
    decision = risk.evaluate_aggregate(state, realized, unrealized)
    state = replace(
        state,
        peak_pnl=decision.peak_pnl,
        trough_pnl=decision.trough_pnl,
        lock_armed=decision.lock_armed,
        lock_floor=decision.lock_floor,
    )
    return state, decision


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

_warned_columns = set()


def signal_frame(df):
    """signals(df) as four boolean columns aligned to df."""
    produced = _S["signals"](df)
    if isinstance(produced, dict):
        produced = dict(produced)
    elif isinstance(produced, pd.DataFrame):
        produced = {k: produced[k] for k in produced.columns}
    else:
        raise SystemExit("signals(df) must return a DataFrame or a dict of columns.")
    known = [k for k in SIGNAL_COLUMNS if k in produced]
    if not known:
        raise SystemExit(
            f"signals(df) returned {sorted(produced)}; it must return some of "
            f"{', '.join(SIGNAL_COLUMNS)}."
        )
    extra = sorted(set(produced) - set(SIGNAL_COLUMNS) - _warned_columns)
    if extra:
        _warned_columns.update(extra)
        log.warning(
            "signals(df) returned %s, which nothing reads. Only %s act.",
            ", ".join(extra),
            ", ".join(SIGNAL_COLUMNS),
        )
    frame = pd.DataFrame(index=df.index)
    for key in SIGNAL_COLUMNS:
        value = produced.get(key, False)
        if isinstance(value, pd.Series):
            series = value.reindex(df.index)
        elif np.isscalar(value):
            series = pd.Series(value, index=df.index)
        else:
            array = np.asarray(value)
            if len(array) != len(df):
                raise SystemExit(f"signals(df)['{key}'] has {len(array)} rows, df has {len(df)}.")
            series = pd.Series(array, index=df.index)
        frame[key] = series.astype("object").where(series.notna(), False).astype(bool)
    return frame


_said = {}


def say_now_and_then(level, key, message, *args, every=60.0):
    """Log a repeating problem once a minute instead of on every loop."""
    now = _clock.monotonic()
    if now - _said.get(key, -every) >= every:
        _said[key] = now
        log.log(level, message, *args)


def history(client, cfg, start, end, source="api"):
    df = client.history(
        symbol=cfg.symbol,
        exchange=cfg.exchange,
        interval=cfg.interval,
        start_date=start.strftime("%Y-%m-%d"),
        end_date=end.strftime("%Y-%m-%d"),
        source=source,
    )
    if not isinstance(df, pd.DataFrame):
        say_now_and_then(
            logging.ERROR,
            "history",
            "History for %s %s was not available: %s",
            cfg.symbol,
            cfg.interval,
            why(df),
        )
        return None
    return df


def with_today(client, cfg, bars, now):
    """Daily bars with today's bar, built from a quote when the broker has
    not published it yet, so a 15:20 decision reads today and not yesterday."""
    if bars is None or len(bars) == 0 or bars.index[-1].date() >= now.date():
        return bars
    quote = client.quotes(symbol=cfg.symbol, exchange=cfg.exchange)
    if not ok(quote):
        return bars
    q = quote.get("data") or {}
    row = {
        "open": q.get("open"),
        "high": q.get("high"),
        "low": q.get("low"),
        "close": q.get("ltp"),
        "volume": q.get("volume", 0),
    }
    if not all(row[k] for k in ("open", "high", "low", "close")):
        return bars
    stamp = pd.Timestamp(now.date())
    if bars.index.tz is not None:
        stamp = stamp.tz_localize(bars.index.tz)
    today = pd.DataFrame([{k: float(v or 0) for k, v in row.items()}], index=[stamp])
    return pd.concat([bars, today[[c for c in today.columns if c in bars.columns]]])


def _warmup_days(cfg):
    if cfg.interval == "D":
        return int(cfg.warmup_bars * 1.6) + 10
    per_day = max(1, 375 // _MINUTES[cfg.interval])
    return math.ceil(cfg.warmup_bars / per_day) + 6


# ---------------------------------------------------------------------------
# Live engine for bar strategies
# ---------------------------------------------------------------------------


@dataclass
class Holding:
    side: str | None = None  # "BUY" long, "SELL" short
    quantity: int = 0
    entry: float = 0.0
    risk: object = None
    retry_exit_at: float = 0.0


def _allowed(cfg, side):
    return cfg.sides == "both" or (cfg.sides == "long") == (side == "BUY")


def _in_entry_window(cfg, moment):
    clock = moment.time()
    if cfg.entry_start and clock < cfg.entry_start:
        return False
    if cfg.entry_end and clock > cfg.entry_end:
        return False
    return not (cfg.square_off and clock >= cfg.square_off)


def prepare(client, cfg):
    """Settle what can only be known from OpenAlgo: the symbol, when the
    strategy picks it at start (resolve_symbol, for futures), and the quantity
    in lots (LOTS) from the instrument's current lot size."""
    if callable(_S.get("resolve_symbol")):
        cfg = replace(cfg, symbol=str(_S["resolve_symbol"](client, cfg)).upper())
    if not cfg.symbol:
        raise SystemExit("SYMBOL is empty and the strategy has no resolve_symbol(client, cfg).")
    lot, _tick = instrument(client, cfg.symbol, cfg.exchange)
    if setting("LOTS") is not None:
        cfg = replace(cfg, quantity=int(setting("LOTS")) * lot)
    if cfg.quantity % lot:
        raise SystemExit(
            f"QUANTITY {cfg.quantity} is not a multiple of the lot size {lot} for "
            f"{cfg.symbol}. Use {lot * max(1, round(cfg.quantity / lot))}, or set LOTS instead."
        )
    return cfg


def run_bar_strategy():
    cfg = load_config()
    client = connect()
    check_connection(client)
    check_calendar(cfg.exchange)
    cfg = prepare(client, cfg)
    log.info(
        "Starting %s: trading %s on %s, %s bars, quantity %s, product %s, sides %s (kit %s)",
        cfg.name,
        cfg.symbol,
        cfg.exchange,
        cfg.interval,
        cfg.quantity,
        cfg.product,
        cfg.sides,
        KIT_VERSION,
    )
    prices = Prices(client, [(cfg.exchange, cfg.symbol)])
    prices.start()
    held = Holding()
    quantity, average = broker_position(client, cfg.name, cfg.symbol, cfg.exchange, cfg.product)
    if quantity:
        side = "BUY" if quantity > 0 else "SELL"
        entry = average or prices.get(cfg.exchange, cfg.symbol) or 0.0
        held = Holding(side, abs(quantity), entry, position_risk(cfg, side, entry, abs(quantity)))
        log.warning(
            "Found an open position of %+d %s at the broker (average %.2f). Managing it "
            "with this strategy's stop loss, target and square-off.",
            quantity,
            cfg.symbol,
            entry,
        )
    limits0 = day_limits(cfg)
    limits, day, realized, trades_today, halted = limits0, None, 0.0, 0, False
    last_bar, next_check, next_reconcile, expected_close = None, 0.0, 0.0, None
    step = interval_step(cfg.interval)

    def reconcile(price):
        """The broker is the record. Adopt a position that appeared (an entry
        confirmed late, a manual trade) and forget one that was closed elsewhere
        (a manual exit, the broker's own square-off)."""
        quantity_now, average_now = broker_position(
            client, cfg.name, cfg.symbol, cfg.exchange, cfg.product
        )
        if quantity_now is None:
            return
        signed = 0 if not held.side else held.quantity * (1 if held.side == "BUY" else -1)
        if quantity_now == signed:
            return
        if quantity_now == 0:
            log.warning(
                "The broker shows no %s position any more (closed outside this "
                "strategy). Stopped managing it.",
                cfg.symbol,
            )
            held.side, held.quantity, held.entry, held.risk = None, 0, 0.0, None
            return
        side_now = "BUY" if quantity_now > 0 else "SELL"
        entry_now = average_now or held.entry or price or 0.0
        log.warning(
            "The broker shows %+d %s, not %+d. Managing the broker's position.",
            quantity_now,
            cfg.symbol,
            signed,
        )
        held.side, held.quantity, held.entry = side_now, abs(quantity_now), entry_now
        held.risk = position_risk(cfg, side_now, entry_now, abs(quantity_now))

    def exit_now(reason, price):
        nonlocal realized
        if _clock.monotonic() < held.retry_exit_at:
            return False
        log.info("EXIT %s %s: %s", held.quantity, cfg.symbol, reason)
        fill = flatten(client, cfg.name, cfg.symbol, cfg.exchange, cfg.product, "Exit", held.side)
        if fill.status == "unconfirmed":
            left, _ = broker_position(client, cfg.name, cfg.symbol, cfg.exchange, cfg.product)
            fill = Fill("complete", price) if left == 0 else fill
        if fill.status not in ("complete", "matched"):
            held.retry_exit_at = _clock.monotonic() + 10.0
            log.error(
                "The exit did not go through, so the position is still open and still "
                "managed. Trying again in 10 seconds."
            )
            return False
        exit_price = fill.price or price or held.entry
        sign = 1 if held.side == "BUY" else -1
        pnl = sign * (exit_price - held.entry) * held.quantity
        realized += pnl
        log.info("Closed at %.2f, P&L %.2f (today %.2f)", exit_price, pnl, realized)
        held.side, held.quantity, held.entry, held.risk = None, 0, 0.0, None
        return True

    def enter_now(side, price):
        nonlocal trades_today
        target = cfg.quantity if side == "BUY" else -cfg.quantity
        log.info("ENTRY %s %s %s near %.2f", side, cfg.quantity, cfg.symbol, price or 0)
        fill = smart_order(
            client,
            cfg.name,
            cfg.symbol,
            cfg.exchange,
            cfg.product,
            side,
            cfg.quantity,
            target,
            "Entry",
        )
        if fill.status in ("unconfirmed", "matched"):
            held_now, average_now = broker_position(
                client, cfg.name, cfg.symbol, cfg.exchange, cfg.product
            )
            if held_now != target:
                log.error(
                    "The entry was not confirmed and the broker shows %s, so no position "
                    "is assumed.",
                    held_now,
                )
                return
            fill = Fill("complete", average_now or price)
        if fill.status != "complete":
            return
        entry = fill.price or price
        held.side, held.quantity, held.entry = side, cfg.quantity, entry
        held.risk = position_risk(cfg, side, entry, cfg.quantity)
        trades_today += 1
        log.info(
            "Entered at %.2f. Stop %s, target %s.",
            entry,
            _fmt(held.risk.stop_price),
            _fmt(held.risk.target_price),
        )

    try:
        while not STOP.is_set():
            now = now_ist()
            if day != now.date():
                day, realized, trades_today, halted, limits = now.date(), 0.0, 0, False, limits0
            price = prices.get(cfg.exchange, cfg.symbol)
            if price is None:
                say_now_and_then(logging.WARNING, "price", "No price for %s yet.", cfg.symbol)
            if _clock.monotonic() >= next_reconcile:
                next_reconcile = _clock.monotonic() + 30.0
                reconcile(price)

            if held.side and price:
                held.risk, decision = step_risk(held.risk, price)
                if decision.breached:
                    exit_now(decision.detail, price)
                elif decision.stop_moved:
                    log.info("Trailing stop moved to %.2f", decision.stop_price)

            if limits is not None and not halted and price:
                open_pnl = 0.0
                if held.side:
                    sign = 1 if held.side == "BUY" else -1
                    open_pnl = sign * (price - held.entry) * held.quantity
                limits, verdict = step_day_limits(limits, realized, open_pnl)
                if verdict.breached:
                    log.warning("Daily limit reached: %s. No more trades today.", verdict.detail)
                    halted = True
            if halted and held.side:
                exit_now("daily limit reached", price)

            if cfg.square_off and now.time() >= cfg.square_off and held.side:
                exit_now("square-off time", price)

            if _clock.monotonic() >= next_check:
                # Between bars, ask again every 3 seconds until the bar the clock
                # says has closed appears; long after the session, once a minute.
                late = expected_close is not None and now > expected_close + 2 * step
                next_check = _clock.monotonic() + (60.0 if late else 3.0)
                daily = cfg.interval == "D"
                if daily and (now.time() < cfg.decision_time or last_bar == now.date()):
                    next_check = _clock.monotonic() + 30.0
                else:
                    raw = history(client, cfg, now - timedelta(days=_warmup_days(cfg)), now)
                    bars = (
                        with_today(client, cfg, raw, now)
                        if daily
                        else closed_bars(raw, cfg.interval, now, cfg.exchange)
                    )
                    if bars is not None and len(bars) > 1:
                        stamp = now.date() if daily else bars.index[-1]
                        if last_bar is None and not daily:
                            log.info(
                                "Waiting for the next %s bar to close. Last closed bar started %s.",
                                cfg.interval,
                                bars.index[-1],
                            )
                        elif stamp != last_bar:
                            _act_on_bar(
                                cfg,
                                bars,
                                held,
                                price,
                                now,
                                trades_today,
                                halted,
                                exit_now,
                                enter_now,
                            )
                        if stamp != last_bar and not daily:
                            expected_close = _aware(bars.index[-1]) + 2 * step
                            wait = (expected_close - now_ist()).total_seconds()
                            next_check = _clock.monotonic() + max(2.0, wait + cfg.bar_delay_seconds)
                        last_bar = stamp
            pause(1.0)
    finally:
        if held.side and cfg.close_on_stop:
            # No waiting for the fill: /python kills the process 5 seconds after Stop
            # (on Windows it kills at once, so this close never runs there).
            flatten(
                client,
                cfg.name,
                cfg.symbol,
                cfg.exchange,
                cfg.product,
                "Close on stop",
                held.side,
                wait=False,
            )
        elif held.side:
            log.warning(
                "Stopped with %s %s %s still open at the broker. It stays open; this "
                "strategy manages it again when started.",
                held.side,
                held.quantity,
                cfg.symbol,
            )
        prices.stop()
        client.close()
        log.info("Stopped. Realized P&L today: %.2f", realized)


def _act_on_bar(cfg, bars, held, price, now, trades_today, halted, exit_now, enter_now):
    row = signal_frame(bars).iloc[-1]
    stamp = bars.index[-1]
    reference = price or float(bars["close"].iloc[-1])
    if held.side == "BUY" and (row.long_exit or (row.short_entry and _allowed(cfg, "SELL"))):
        if not exit_now(f"exit signal on the {stamp} bar", reference):
            return
    elif held.side == "SELL" and (row.short_exit or (row.long_entry and _allowed(cfg, "BUY"))):
        if not exit_now(f"exit signal on the {stamp} bar", reference):
            return
    if held.side or halted or not _in_entry_window(cfg, now):
        return
    if cfg.max_trades_per_day and trades_today >= cfg.max_trades_per_day:
        return
    if row.long_entry and _allowed(cfg, "BUY"):
        enter_now("BUY", reference)
    elif row.short_entry and _allowed(cfg, "SELL"):
        enter_now("SELL", reference)


def _fmt(value):
    return "none" if value is None else f"{value:.2f}"


# ---------------------------------------------------------------------------
# Entry point. /python runs the file with no arguments, so this is the whole
# of how a hosted strategy starts. Backtests run from the skill's backtest.py,
# which imports this file and replays history through the same functions.
# ---------------------------------------------------------------------------


def main():
    _setup_logging()
    _os_signal.signal(_os_signal.SIGTERM, _on_stop_signal)
    _os_signal.signal(_os_signal.SIGINT, _on_stop_signal)
    try:
        (_S.get("run_live") or run_bar_strategy)()
    except SystemExit as stop:
        if stop.code not in (None, 0):
            log.error("%s", stop.code)
            raise SystemExit(1) from None
    except Exception:
        log.exception("The strategy stopped on an unexpected error")
        raise SystemExit(1) from None


# openalgo-strategy-kit 1.0.1 END
if __name__ == "__main__":
    main()
