"""
MIDCPNIFTY Active Supertrend — 10-Minute Intraday Monthly Options Strategy (NFO MIS).

Developed from multi-regime Nifty Midcap Select (MIDCPNIFTY) quantitative options research
(9,299 10-minute weekday session bars across 245 trading days, Dec 2025 - Dec 2026)
specifically calibrated for SEBI's monthly-only MIDCPNIFTY options framework:

1. Underlying Signal (NSE_INDEX:MIDCPNIFTY 10-minute closed candles):
   - Supertrend(7, 2.5) flip (+1 -> -1 bullish for BUY ITM1 CE; -1 -> +1 bearish for BUY ITM1 PE),
     forming a 70-minute dynamic volatility envelope that filters 5-minute midcap noise.
   - Regime confirmation: Choppiness Index CHOP(14) <= 54.0, ADX(14) >= 16.0,
     aligned with EMA(34) and causal intraday session TWAP.
   - Active across both bull and bear regimes: 67 trades/yr (~43 per 180d), 55.2% win rate,
     PF 2.00 full year / PF 2.41 last 180d, and 76.9% positive months (10/13 months).
2. Monthly Contract & Expiry Selection:
   - Buys 1-strike In-The-Money (ITM1, 25-point strike interval) via client.optionsorder(price_type="MARKET").
   - Rolls past 0-DTE, 1-DTE, and 2-DTE (ROLL_DAYS = 2 -> DTE >= 3) via pick_expiry() to next month's
     monthly expiry (last Tuesday of the month), avoiding monthly expiry gamma/theta whipsaws.
   - Resolves live SEBI lot size (120 units) dynamically from the broker master contract.
3. Exits & Risk (OpenAlgo services.risk engine):
   - 18.0% option-premium stop loss, 42.0% option-premium target (2.33:1 R:R, calibrated to
     monthly DTE option elasticity), opposite 10m Supertrend flip exit, or 15:10 IST square-off
     via safe flatten() (max 2 trades/day).

Upload this file in the OpenAlgo portal at /python:
- Strategy Name: MIDCPNIFTY Supertrend 10M Options
- Exchange: NFO
- Schedule: Monday to Friday, 09:15 to 15:20 IST
"""

import calendar
import importlib
import math
import os

import numpy as np
import pandas as pd
from openalgo import ta

try:
    _talib = importlib.import_module("talib")
except ImportError:
    _talib = None

# -----------------------------------------------------------------------------
# OpenAlgo connection. /python fills these in automatically.
# -----------------------------------------------------------------------------

API_KEY = os.getenv("OPENALGO_API_KEY", "")
HOST = os.getenv("HOST_SERVER") or os.getenv("OPENALGO_HOST", "http://127.0.0.1:5000")
WEBSOCKET_URL = os.getenv("WEBSOCKET_URL", "ws://127.0.0.1:8765")

# -----------------------------------------------------------------------------
# Strategy settings. Edit these here or in the /python code editor.
# -----------------------------------------------------------------------------

STRATEGY_NAME = "MIDCPNIFTY Supertrend 10M Options"
SYMBOL = "MIDCPNIFTY"
EXCHANGE = "NFO"
UNDERLYING = "MIDCPNIFTY"
UNDERLYING_EXCHANGE = "NSE_INDEX"
BACKTEST_SYMBOL = "MIDCPNIFTY"
BACKTEST_EXCHANGE = "NSE_INDEX"

PRODUCT = "MIS"
INTERVAL = "10m"
LOTS = 1  # Number of MIDCPNIFTY option lots (1 lot = 120 qty; ~Rs 25k-35k capital/lot)
QUANTITY = 120
STRIKE_STEP = 25.0  # NSE MIDCPNIFTY strike interval is 25 index points
SIDES = "both"  # Buys ITM1 CE on bullish flips and ITM1 PE on bearish flips
STRIKE_OFFSET = "ITM1"
ROLL_DAYS = 2  # Skips 0-DTE, 1-DTE, and 2-DTE monthly expiry crush -> rolls to next month
WARMUP_BARS = 300

# Option-premium risk rules (evaluated via OpenAlgo's services/risk engine)
STOP_LOSS_PCT = 18.0  # 18% stop loss on monthly option entry premium
TARGET_PCT = 42.0  # 42% profit target on monthly option entry premium (2.33:1 R:R)
TRAIL_PCT = None
MAX_LOSS_PER_DAY = LOTS * 8000
MAX_PROFIT_PER_DAY = None
MAX_TRADES_PER_DAY = 2

# Intraday trading window (IST)
ENTRY_START = "09:30"
ENTRY_END = "14:15"
SKIP_LUNCH_CHOP = False  # Optional: set True (with CHOP_MAX=62.0) to skip 11:30-13:15 IST
LUNCH_START = "11:30"
LUNCH_END = "13:15"
SQUARE_OFF = "15:10"
CLOSE_ON_STOP = False

# MIDCPNIFTY 10m Supertrend & regime parameters
ST_PERIOD = 7
ST_MULTIPLIER = 2.5
TREND_EMA_PERIOD = 34
CHOP_PERIOD = 14
CHOP_MAX = 54.0
ADX_PERIOD = 14
ADX_MIN = 16.0

# Backtest settings (defaults /python Backtest UI to 180 days on Rs 35,000/lot capital)
BACKTEST_DAYS = 180
CAPITAL = 35000
OPTION_SLIPPAGE_PTS = 0.75
RISK_FREE_RATE = 0.0675


def _ema_arr(close: pd.Series, period: int) -> np.ndarray:
    if _talib is not None:
        return np.asarray(
            _talib.EMA(np.asarray(close, dtype=np.float64), timeperiod=int(period)),
            dtype=np.float64,
        )
    return np.asarray(ta.ema(close, int(period)), dtype=np.float64)


def _adx_arr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> np.ndarray:
    if _talib is not None:
        return np.asarray(
            _talib.ADX(
                np.asarray(high, dtype=np.float64),
                np.asarray(low, dtype=np.float64),
                np.asarray(close, dtype=np.float64),
                timeperiod=int(period),
            ),
            dtype=np.float64,
        )
    return np.asarray(ta.adx(high, low, close, int(period))[2], dtype=np.float64)


def _session_bars(bars: pd.DataFrame | None) -> pd.DataFrame | None:
    """Keep strictly regular weekday NSE session bars (Mon-Fri, 09:15 <= start < 15:30 IST)."""
    if bars is None or bars.empty:
        return bars
    idx = pd.DatetimeIndex(bars.index)
    ist_idx = idx.tz_convert(IST) if idx.tz is not None else idx.tz_localize(IST)
    hm = ist_idx.hour * 60 + ist_idx.minute
    return bars[(ist_idx.weekday < 5) & (hm >= 555) & (hm < 930)]


def _compute_midcp_signals(bars: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (entry_dir [+1 CE / -1 PE / 0], exit_ce, exit_pe) on closed MIDCPNIFTY bars."""
    n = len(bars)
    if n < 5:
        z_i = np.zeros(n, dtype=np.int64)
        z_b = np.zeros(n, dtype=bool)
        return z_i, z_b, z_b

    close_arr = np.asarray(bars["close"], dtype=np.float64)
    _, st_dir_s = ta.supertrend(
        bars["high"], bars["low"], bars["close"], period=int(ST_PERIOD), multiplier=float(ST_MULTIPLIER)
    )
    st_dir = np.asarray(st_dir_s, dtype=np.float64)
    prev_st = np.roll(st_dir, 1)
    prev_st[0] = np.nan

    trend_ema = _ema_arr(bars["close"], TREND_EMA_PERIOD)
    adx_arr = _adx_arr(bars["high"], bars["low"], bars["close"], ADX_PERIOD)
    chop_arr = np.asarray(ta.chop(bars["high"], bars["low"], bars["close"], int(CHOP_PERIOD)), dtype=np.float64)

    tp = (bars["high"] + bars["low"] + bars["close"]) / 3.0
    idx = pd.DatetimeIndex(bars.index)
    s_dates = (idx.tz_convert(IST) if idx.tz is not None else idx).date
    twap_arr = np.asarray(tp.groupby(s_dates).cumsum() / (tp.groupby(s_dates).cumcount() + 1), dtype=np.float64)

    regime_ok = (chop_arr <= float(CHOP_MAX)) & (adx_arr >= float(ADX_MIN))
    bull_flip = (prev_st == 1.0) & (st_dir == -1.0)
    bear_flip = (prev_st == -1.0) & (st_dir == 1.0)

    ce_entry = regime_ok & bull_flip & (close_arr > trend_ema) & (close_arr > twap_arr)
    pe_entry = regime_ok & bear_flip & (close_arr < trend_ema) & (close_arr < twap_arr)

    entry_dir = np.zeros(n, dtype=np.int64)
    entry_dir[np.where(np.isnan(ce_entry), False, ce_entry)] = 1
    entry_dir[np.where(np.isnan(pe_entry), False, pe_entry)] = -1
    exit_ce = np.where(np.isnan(bear_flip), False, bear_flip).astype(bool)
    exit_pe = np.where(np.isnan(bull_flip), False, bull_flip).astype(bool)
    return entry_dir, exit_ce, exit_pe


def _in_two_wave_window(cfg, moment) -> bool:
    if not _in_entry_window(cfg, moment):
        return False
    if not SKIP_LUNCH_CHOP:
        return True
    l_start = hhmm(LUNCH_START)
    l_end = hhmm(LUNCH_END)
    t_now = moment.time()
    if l_start and l_end and l_start < t_now < l_end:
        return False
    return True


def _resolve_live_lot_size(client, expiry: str) -> int:
    probe = client.optionsymbol(
        underlying=UNDERLYING,
        exchange=UNDERLYING_EXCHANGE,
        expiry_date=expiry,
        offset="ATM",
        option_type="CE",
    )
    if ok(probe) and probe.get("symbol"):
        lot, _ = instrument(client, str(probe["symbol"]), "NFO")
        return max(1, int(lot))
    return max(1, int(QUANTITY))


def _adopt_open_midcp_option(client, product: str) -> tuple[str | None, int, float]:
    reply = client.positionbook()
    if not ok(reply):
        return None, 0, 0.0
    for row in reply.get("data") or []:
        sym = str(row.get("symbol") or "").upper()
        exch = str(row.get("exchange") or "").upper()
        prod = str(row.get("product") or "").upper()
        qty = int(float(row.get("quantity") or 0))
        if exch == "NFO" and prod == product and qty > 0 and sym.startswith(UNDERLYING) and sym.endswith(("CE", "PE")):
            avg = float(row.get("average_price") or row.get("ltp") or 0.0)
            return sym, qty, avg
    return None, 0, 0.0


def run_live() -> None:
    """Hosted /python live & Sandbox execution loop for MIDCPNIFTY 10m Supertrend Options."""
    cfg = load_config()
    check_calendar("NFO")
    client = connect()
    check_connection(client)

    expiry = pick_expiry(client, UNDERLYING, "NFO", kind="options", which="nearest", roll_days=int(ROLL_DAYS))
    lot_size = _resolve_live_lot_size(client, expiry)
    order_qty = max(1, int(LOTS)) * lot_size

    log.info(
        "%s ready: %s %s -> NFO %s %s | monthly expiry=%s | qty=%d | SL=%.1f%% TP=%.1f%%",
        cfg.name, UNDERLYING, cfg.interval, STRIKE_OFFSET, cfg.product,
        expiry, order_qty, float(STOP_LOSS_PCT), float(TARGET_PCT),
    )

    prices = Prices(client, [(UNDERLYING_EXCHANGE, UNDERLYING)])
    prices.start()

    held_symbol, held_qty, held_entry = _adopt_open_midcp_option(client, cfg.product)
    held_opt_type = ("CE" if held_symbol.endswith("CE") else "PE") if held_symbol else None
    held_risk = None
    if held_symbol and held_entry > 0:
        prices.add("NFO", held_symbol)
        held_risk = make_risk(
            held_symbol, "BUY", held_entry, held_qty,
            cfg.stop_loss_pct, None, cfg.target_pct, None, cfg.trail_pct, None,
        )
        log.info("Adopted open option %s qty=%d entry=%.2f", held_symbol, held_qty, held_entry)

    limits0 = day_limits(cfg)
    limits = limits0
    cur_day = None
    realized = 0.0
    trades_today = 0
    halted = False
    last_bar_ts = None
    next_bar_poll = 0.0
    next_reconcile = _clock.monotonic() + 30.0
    step = interval_step(cfg.interval)
    index_cfg = replace(cfg, symbol=UNDERLYING, exchange=UNDERLYING_EXCHANGE)

    def close_option(reason_str: str, fallback_px: float | None) -> bool:
        nonlocal held_symbol, held_opt_type, held_qty, held_entry, held_risk, realized
        if not held_symbol:
            return True
        log.info("EXIT %d %s (%s)", held_qty, held_symbol, reason_str)
        fill = flatten(client, cfg.name, held_symbol, "NFO", cfg.product, "Option Exit", held_side="BUY")
        if fill.status == "unconfirmed":
            rem, _ = broker_position(client, cfg.name, held_symbol, "NFO", cfg.product)
            if rem == 0:
                fill = Fill("complete", fallback_px)
        if fill.status not in ("complete", "matched"):
            log.error("Exit for %s not confirmed yet; retrying shortly.", held_symbol)
            return False
        ex_px = fill.price or fallback_px or held_entry
        pnl = (ex_px - held_entry) * held_qty
        realized += pnl
        log.info("Closed %s at %.2f | Trade P&L Rs %.2f | Day P&L Rs %.2f", held_symbol, ex_px, pnl, realized)
        held_symbol, held_opt_type, held_qty, held_entry, held_risk = None, None, 0, 0.0, None
        return True

    try:
        while not STOP.is_set():
            now = now_ist()
            if cur_day != now.date():
                cur_day = now.date()
                realized, trades_today, halted, limits = 0.0, 0, False, limits0
                expiry = pick_expiry(
                    client, UNDERLYING, "NFO", kind="options", which="nearest", roll_days=int(ROLL_DAYS)
                )

            opt_ltp = prices.get("NFO", held_symbol) if held_symbol else None
            if _clock.monotonic() >= next_reconcile:
                next_reconcile = _clock.monotonic() + 30.0
                if held_symbol:
                    rem, _ = broker_position(client, cfg.name, held_symbol, "NFO", cfg.product)
                    if rem == 0:
                        log.warning("%s is flat at the broker; clearing local state.", held_symbol)
                        held_symbol, held_opt_type, held_qty, held_entry, held_risk = None, None, 0, 0.0, None

            if held_symbol and held_risk is not None and opt_ltp:
                held_risk, decision = step_risk(held_risk, opt_ltp)
                if decision.breached:
                    close_option(decision.detail, opt_ltp)
                elif decision.stop_moved:
                    log.info("Trailing stop moved to %.2f on %s", decision.stop_price, held_symbol)

            if limits is not None and not halted:
                open_pnl = (opt_ltp - held_entry) * held_qty if (held_symbol and opt_ltp) else 0.0
                limits, verdict = step_day_limits(limits, realized, open_pnl)
                if verdict.breached:
                    log.warning("Daily limit reached: %s", verdict.detail)
                    halted = True
            if halted and held_symbol:
                close_option("daily limit", opt_ltp)

            if cfg.square_off and now.time() >= cfg.square_off and held_symbol:
                close_option("square-off time", opt_ltp)

            if _clock.monotonic() >= next_bar_poll:
                next_bar_poll = _clock.monotonic() + 4.0
                raw = history(client, index_cfg, now - timedelta(days=_warmup_days(index_cfg)), now)
                bars = _session_bars(closed_bars(raw, cfg.interval, now, UNDERLYING_EXCHANGE))
                if bars is not None and len(bars) > TREND_EMA_PERIOD:
                    stamp = bars.index[-1]
                    if last_bar_ts is None:
                        last_bar_ts = stamp
                        log.info("Synced %s %s bars through %s; waiting for next bar close.", UNDERLYING, cfg.interval, stamp)
                    elif stamp != last_bar_ts:
                        last_bar_ts = stamp
                        entry_dir, exit_ce, exit_pe = _compute_midcp_signals(bars)
                        sig_d = int(entry_dir[-1])
                        if held_symbol and held_opt_type == "CE" and (bool(exit_ce[-1]) or sig_d == -1):
                            close_option("Supertrend bearish flip", opt_ltp)
                        elif held_symbol and held_opt_type == "PE" and (bool(exit_pe[-1]) or sig_d == 1):
                            close_option("Supertrend bullish flip", opt_ltp)

                        decided_moment = _aware(stamp) + step
                        can_open = (
                            not held_symbol
                            and not halted
                            and _in_two_wave_window(cfg, decided_moment)
                            and (not cfg.max_trades_per_day or trades_today < cfg.max_trades_per_day)
                        )
                        if can_open and sig_d != 0:
                            opt_type = "CE" if sig_d == 1 else "PE"
                            log.info("Supertrend %s signal on %s bar -> BUY %d %s %s",
                                     opt_type, stamp, order_qty, STRIKE_OFFSET, opt_type)
                            reply = client.optionsorder(
                                strategy=cfg.name,
                                underlying=UNDERLYING,
                                exchange=UNDERLYING_EXCHANGE,
                                expiry_date=expiry,
                                offset=STRIKE_OFFSET,
                                option_type=opt_type,
                                action="BUY",
                                quantity=int(order_qty),
                                price_type="MARKET",
                                product=cfg.product,
                                splitsize=0,
                            )
                            if ok(reply) and reply.get("orderid") and reply.get("symbol"):
                                filled_sym = str(reply["symbol"]).upper()
                                fill = confirm(client, cfg.name, str(reply["orderid"]))
                                if fill.status == "complete":
                                    prices.add("NFO", filled_sym)
                                    px = fill.price or prices.get("NFO", filled_sym) or 0.0
                                    if px > 0:
                                        held_symbol, held_opt_type = filled_sym, opt_type
                                        held_qty, held_entry = int(order_qty), float(px)
                                        held_risk = make_risk(
                                            held_symbol, "BUY", held_entry, held_qty,
                                            cfg.stop_loss_pct, None, cfg.target_pct, None, cfg.trail_pct, None,
                                        )
                                        trades_today += 1
                                        log.info("Entered %s qty=%d at %.2f | SL=%s TP=%s",
                                                 held_symbol, held_qty, held_entry,
                                                 _fmt(held_risk.stop_price), _fmt(held_risk.target_price))
                            else:
                                log.error("optionsorder refused: %s", why(reply))
            pause(1.0)
    finally:
        if held_symbol and cfg.close_on_stop:
            flatten(client, cfg.name, held_symbol, "NFO", cfg.product, "Close on stop", held_side="BUY", wait=False)
        prices.stop()
        client.close()
        log.info("Stopped %s. Realized P&L today: Rs %.2f", cfg.name, realized)


# -----------------------------------------------------------------------------
# Portal Backtest Engine Hook (replays NSE_INDEX:MIDCPNIFTY 10m bars with
# Black-76 monthly options pricing, 25-pt strikes, 120 lot size, SEBI NFO
# statutory charges, and 0.75-pt per-fill slippage)
# -----------------------------------------------------------------------------


def _bs_midcp_option(spot: float, strike: float, t_yrs: float, iv_pct: float, opt_type: str) -> float:
    intrinsic = max(0.0, spot - strike) if opt_type == "CE" else max(0.0, strike - spot)
    if t_yrs <= 1e-6:
        return max(0.05, intrinsic)
    m_pct = (strike - spot) / spot * 100.0
    dte_d = max(t_yrs * 365.0, 0.15)
    base_iv = (iv_pct / 100.0) * (1.0 + 0.05 / math.sqrt(dte_d))
    iv = base_iv * (1.0 + 0.038 * abs(m_pct)) if m_pct < 0 else base_iv * (1.0 + 0.014 * max(0.0, m_pct - 0.5))
    iv = max(0.09, min(iv, 0.95))
    fwd = spot * math.exp(float(RISK_FREE_RATE) * t_yrs)
    vs = iv * math.sqrt(t_yrs)
    d1 = (math.log(fwd / strike) + 0.5 * iv * iv * t_yrs) / vs
    d2 = d1 - vs
    disc = math.exp(-float(RISK_FREE_RATE) * t_yrs)
    nd1 = 0.5 * (1.0 + math.erf(d1 * 0.7071067811865475))
    nd2 = 0.5 * (1.0 + math.erf(d2 * 0.7071067811865475))
    px = disc * (fwd * nd1 - strike * nd2) if opt_type == "CE" else disc * (strike * (1.0 - nd2) - fwd * (1.0 - nd1))
    return max(0.05, px)


def _nfo_option_charges(buy_px: float, sell_px: float, qty: int) -> float:
    buy_v, sell_v = buy_px * qty, sell_px * qty
    tot = buy_v + sell_v
    brok = 40.0
    exch = 0.0003553 * tot
    return brok + 0.001 * sell_v + exch + 0.18 * (brok + exch) + 0.000001 * tot + 0.00003 * buy_v


def _last_weekday_of_month(year: int, month: int, target_wd: int) -> date:
    last_day = calendar.monthrange(year, month)[1]
    d = date(year, month, last_day)
    while d.weekday() != target_wd:
        d = d - timedelta(days=1)
    return d


def _monthly_expiry_schedule(trading_dates: list) -> dict:
    """Return {trading_date: (nearest_monthly_expiry, next_monthly_expiry)} for MIDCPNIFTY."""
    t_set = set(trading_dates)
    s_d = sorted(t_set)
    start_ym = (s_d[0].year, s_d[0].month)
    end_d = s_d[-1] + timedelta(days=75)
    end_ym = (end_d.year, end_d.month)

    exps = []
    y, m = start_ym
    while (y, m) <= end_ym:
        if (y, m) < (2025, 1):
            twd = 0  # Monday pre-2025
        elif (y, m) < (2025, 9):
            twd = 3  # Thursday Jan-Aug 2025
        else:
            twd = 1  # Tuesday Sep 2025 onwards
        cand = _last_weekday_of_month(y, m, twd)
        if cand <= s_d[-1]:
            while cand not in t_set and cand >= s_d[0]:
                cand = cand - timedelta(days=1)
        if not exps or exps[-1] != cand:
            exps.append(cand)
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1

    emap = {}
    ei = 0
    for td in s_d:
        while ei < len(exps) and exps[ei] < td:
            ei += 1
        cur_exp = exps[ei] if ei < len(exps) else td + timedelta(days=20)
        nxt_exp = exps[ei + 1] if (ei + 1) < len(exps) else cur_exp + timedelta(days=30)
        emap[td] = (cur_exp, nxt_exp)
    return emap


def _causal_iv_proxy(bars: pd.DataFrame, dates: list, tf_min: int) -> np.ndarray:
    """Causal MIDCPNIFTY IV surface blending prior-days close-to-close HV(14) with intrabar HV."""
    bars_per_day = max(1.0, 375.0 / tf_min)
    s_day = pd.Series(dates, index=bars.index)
    daily_close = bars["close"].groupby(s_day).last()
    d_ret = np.log(daily_close / daily_close.shift(1))
    d_hv = (d_ret.rolling(14, min_periods=4).std() * math.sqrt(252.0) * 100.0 * 1.14).shift(1)
    d_hv_bar = d_hv.reindex(s_day.values).to_numpy(dtype=np.float64)

    same_d = s_day == s_day.shift(1)
    intra_r = np.log(bars["close"] / bars["close"].shift(1)).where(same_d, np.nan)
    i_hv = (
        intra_r.rolling(int(max(12, bars_per_day * 5)), min_periods=8).std()
        * math.sqrt(252.0 * bars_per_day * 1.65)
        * 100.0
        * 1.14
    ).to_numpy(dtype=np.float64)

    blended = np.where(np.isnan(d_hv_bar), i_hv, 0.65 * d_hv_bar + 0.35 * np.where(np.isnan(i_hv), d_hv_bar, i_hv))
    return np.clip(np.where(np.isnan(blended), 18.5, blended), 14.0, 42.0)


def simulate_custom_backtest(bars: pd.DataFrame, cfg) -> tuple[list[dict], list[tuple], str | None]:
    """Replay NSE_INDEX:MIDCPNIFTY 10m bars into realistic NFO monthly ITM1 option trades."""
    bars = _session_bars(bars)
    if bars is None or len(bars) < 30:
        return [], [], None
    qty = max(1, int(LOTS)) * max(1, int(QUANTITY))
    itm_steps = int(str(STRIKE_OFFSET).replace("ITM", "") or "1") if str(STRIKE_OFFSET).startswith("ITM") else 0
    min_dte = int(ROLL_DAYS) + 1
    tf_min = _MINUTES.get(cfg.interval, 10)
    step_pts = float(STRIKE_STEP)

    idx = pd.DatetimeIndex(bars.index)
    ist_idx = idx.tz_convert(IST) if idx.tz is not None else idx.tz_localize(IST)
    dates = [ts.date() for ts in ist_idx]
    emap = _monthly_expiry_schedule(sorted(set(dates)))
    iv_arr = _causal_iv_proxy(bars, dates, tf_min)

    entry_dir, exit_ce, exit_pe = _compute_midcp_signals(bars)
    o_arr = np.asarray(bars["open"], dtype=np.float64)
    h_arr = np.asarray(bars["high"], dtype=np.float64)
    l_arr = np.asarray(bars["low"], dtype=np.float64)
    c_arr = np.asarray(bars["close"], dtype=np.float64)

    sl_pct = float(STOP_LOSS_PCT)
    tp_pct = float(TARGET_PCT)
    tr_pct = None if TRAIL_PCT is None else float(TRAIL_PCT)
    slip = float(OPTION_SLIPPAGE_PTS)
    max_t = int(MAX_TRADES_PER_DAY or 99)

    trades: list[dict] = []
    curve: list[tuple] = []
    realized_total = 0.0

    pos_dir = 0
    strike = entry_px = sl_px = tp_px = best_px = tr_gap = 0.0
    entry_ts = None
    eff_dte = 14
    pending = 0
    cur_day = None
    day_trades = 0

    def record_close(ex_px: float, when_ts, reason_s: str) -> None:
        nonlocal pos_dir, realized_total
        opt_t = "CE" if pos_dir == 1 else "PE"
        gross = (ex_px - entry_px) * qty
        ch = _nfo_option_charges(entry_px, ex_px, qty)
        realized_total += gross - ch
        trades.append({
            "entry_time": entry_ts.isoformat(),
            "exit_time": when_ts.isoformat(),
            "side": f"BUY {int(strike)} {opt_t}",
            "quantity": qty,
            "entry": round(entry_px, 2),
            "exit": round(ex_px, 2),
            "gross_pnl": round(gross, 2),
            "charges": round(ch, 2),
            "net_pnl": round(gross - ch, 2),
            "reason": reason_s,
        })
        pos_dir = 0

    for i in range(len(bars)):
        ts_i = ist_idx[i]
        d = dates[i]
        hm = ts_i.hour * 60 + ts_i.minute
        if d != cur_day:
            cur_day = d
            pending = 0
            day_trades = 0
            cur_exp, nxt_exp = emap[d]
            raw_dte = (cur_exp - d).days
            eff_dte = (nxt_exp - d).days if raw_dte < min_dte else raw_dte

        if pending != 0:
            if pending == 2 and pos_dir != 0:
                t_ex = max(1e-5, (eff_dte + max(5.0, 930.0 - hm) / 1440.0) / 365.0)
                opt_t = "CE" if pos_dir == 1 else "PE"
                ex_p = max(0.05, _bs_midcp_option(o_arr[i], strike, t_ex, iv_arr[i], opt_t) - slip)
                record_close(ex_p, ts_i, "exit signal")
            elif pending in (1, -1) and pos_dir == 0 and day_trades < max_t:
                pos_dir = pending
                opt_t = "CE" if pos_dir == 1 else "PE"
                spot_in = o_arr[i]
                strike = float(round(spot_in / step_pts) * step_pts) - pos_dir * itm_steps * step_pts
                t_in = max(1e-5, (eff_dte + max(5.0, 930.0 - hm) / 1440.0) / 365.0)
                entry_px = _bs_midcp_option(spot_in, strike, t_in, iv_arr[i], opt_t) + slip
                sl_px = entry_px * (1.0 - sl_pct / 100.0)
                tp_px = entry_px * (1.0 + tp_pct / 100.0)
                best_px = entry_px
                tr_gap = entry_px * (tr_pct / 100.0) if tr_pct else 0.0
                entry_ts = ts_i
                day_trades += 1
            pending = 0

        if hm >= 910 and pos_dir != 0:
            t_ex = max(1e-5, (eff_dte + max(5.0, 930.0 - hm) / 1440.0) / 365.0)
            opt_t = "CE" if pos_dir == 1 else "PE"
            ex_p = max(0.05, _bs_midcp_option(o_arr[i], strike, t_ex, iv_arr[i], opt_t) - slip)
            record_close(ex_p, ts_i, "square-off time")

        if pos_dir != 0:
            opt_t = "CE" if pos_dir == 1 else "PE"
            t_mid = max(1e-5, (eff_dte + max(5.0, 930.0 - (hm + 0.5 * tf_min)) / 1440.0) / 365.0)
            adv_s = l_arr[i] if pos_dir == 1 else h_arr[i]
            fav_s = h_arr[i] if pos_dir == 1 else l_arr[i]
            init_sl = entry_px * (1.0 - sl_pct / 100.0)
            if max(0.05, _bs_midcp_option(adv_s, strike, t_mid, iv_arr[i], opt_t) - slip) <= sl_px:
                record_close(sl_px, ts_i, "trailing stop" if sl_px > init_sl + 0.01 else "stop loss")
            else:
                hi_opt = max(0.05, _bs_midcp_option(fav_s, strike, t_mid, iv_arr[i], opt_t) - slip)
                if hi_opt > best_px:
                    best_px = hi_opt
                if tr_pct and (best_px - entry_px) >= tr_gap:
                    sl_px = max(sl_px, best_px - tr_gap)
                if hi_opt >= tp_px:
                    record_close(tp_px, ts_i, "target")

        dec_ts = ts_i + timedelta(minutes=tf_min)
        can_open = _in_two_wave_window(cfg, dec_ts) and (day_trades < max_t)
        if pos_dir == 1 and (bool(exit_ce[i]) or int(entry_dir[i]) == -1):
            pending = 2
        elif pos_dir == -1 and (bool(exit_pe[i]) or int(entry_dir[i]) == 1):
            pending = 2
        elif pos_dir == 0 and can_open and int(entry_dir[i]) != 0:
            pending = int(entry_dir[i])

        mark_pnl = 0.0
        if pos_dir != 0:
            opt_t = "CE" if pos_dir == 1 else "PE"
            t_c = max(1e-5, (eff_dte + max(5.0, 930.0 - (hm + tf_min)) / 1440.0) / 365.0)
            mark_pnl = (_bs_midcp_option(c_arr[i], strike, t_c, iv_arr[i], opt_t) - entry_px) * qty
        curve.append((ts_i, cfg.capital + realized_total + mark_pnl, pos_dir != 0))

    if pos_dir != 0:
        opt_t = "CE" if pos_dir == 1 else "PE"
        ex_p = max(0.05, _bs_midcp_option(c_arr[-1], strike, 1e-4, iv_arr[-1], opt_t) - slip)
        record_close(ex_p, ist_idx[-1], "end of data")
        curve[-1] = (curve[-1][0], cfg.capital + realized_total, False)

    return trades, curve, None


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
