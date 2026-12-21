"""Inspect and backtest hosted /python strategies safely out-of-process.

Static inspection reads a strategy's module-level constants and checks whether
``signals(df)`` is defined without importing or executing the file. Backtest
execution fetches OHLCV history through OpenAlgo's own history service and runs
the replay inside :mod:`services.python_strategy_backtest_worker`.
"""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy.exc import OperationalError

from database.symbol import SymToken, db_session
from services.history_service import get_history
from utils import real_threading
from utils.constants import VALID_EXCHANGES
from utils.logging import get_logger

logger = get_logger(__name__)

IST = ZoneInfo("Asia/Kolkata")
SUPPORTED_INTERVALS = frozenset({"1m", "3m", "5m", "10m", "15m", "30m", "1h", "60m", "D"})
CASH_EXCHANGES = frozenset({"NSE", "BSE"})
INDEX_EXCHANGES = frozenset({"NSE_INDEX", "BSE_INDEX", "MCX_INDEX"})
REPO_ROOT = Path(__file__).resolve().parent.parent
WORKER_TIMEOUT_SECONDS = 45.0
MAX_CONCURRENT_BACKTESTS = 2
MAX_SPAN_DAYS = 3650
MAX_UNIVERSE_SYMBOLS = 20

_run_slot_lock = real_threading.Lock()
_active_backtests = 0


@dataclass(frozen=True)
class StrategyBacktestInfo:
    """Static metadata extracted from a strategy source file."""

    can_backtest: bool
    reason: str | None
    strategy_name: str
    symbol: str
    exchange: str
    product: str
    interval: str
    quantity: int
    lots: int | None
    sides: str
    stop_loss_pct: float | None
    stop_loss_points: float | None
    target_pct: float | None
    target_points: float | None
    trail_pct: float | None
    trail_points: float | None
    entry_start: str | None
    entry_end: str | None
    square_off: str | None
    max_loss_per_day: float | None
    max_trades_per_day: int | None
    capital: float
    backtest_days: int
    default_source: str
    universe: tuple[str, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize static metadata for the /python backtest setup view."""
        return asdict(self)


@dataclass(frozen=True)
class BacktestRequest:
    """Validated parameters for running a single strategy backtest."""

    start_date: date
    end_date: date
    source: str
    capital: float | None


@dataclass(frozen=True)
class BacktestAuthContext:
    """Broker credentials from the trader's browser session for source='api'."""

    auth_token: str | None
    feed_token: str | None
    broker: str | None


def _eval_const_expr(node: ast.AST, env: dict[str, object]) -> object:
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Mult)
    ):
        left = _eval_const_expr(node.left, env)
        right = _eval_const_expr(node.right, env)
        if (
            isinstance(left, int | float)
            and not isinstance(left, bool)
            and isinstance(right, int | float)
            and not isinstance(right, bool)
        ):
            return left * right
    return ast.literal_eval(node)


def _literal_assignments(tree: ast.Module) -> dict[str, object]:
    found: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id.isupper():
                try:
                    found[target.id] = _eval_const_expr(node.value, found)
                except (ValueError, SyntaxError, TypeError):
                    continue
    return found


def _opt_num(mapping: dict[str, object], key: str) -> float | None:
    val = mapping.get(key)
    if isinstance(val, int | float) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _opt_whole(mapping: dict[str, object], key: str) -> int | None:
    val = mapping.get(key)
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return None


def _opt_str(mapping: dict[str, object], key: str) -> str | None:
    val = mapping.get(key)
    return val.strip() if isinstance(val, str) and val.strip() else None


def _opt_symbol_tuple(mapping: dict[str, object], key: str) -> tuple[str, ...] | None:
    val = mapping.get(key)
    if not isinstance(val, list | tuple) or not val:
        return None
    out: list[str] = []
    seen: set[str] = set()
    for item in val:
        if not isinstance(item, str) or not item.strip():
            return None
        sym = item.strip().upper()
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    return tuple(out) if out else None


def _refusal_reason(
    fns: set[str],
    consts: dict[str, object],
    symbol: str,
    exchange: str,
    interval: str,
    universe: tuple[str, ...] | None,
) -> str | None:
    no_bt = _opt_str(consts, "NO_BACKTEST_REASON")
    if no_bt:
        return no_bt
    if universe is not None and len(universe) > MAX_UNIVERSE_SYMBOLS:
        return (
            f"UNIVERSE contains {len(universe)} symbols; portal backtesting supports "
            f"at most {MAX_UNIVERSE_SYMBOLS} symbols per basket."
        )
    if "signals" not in fns and "simulate_custom_backtest" not in fns:
        return (
            "This strategy has no signals(df) function, so its history cannot be replayed. "
            "Define signals(df) with the openalgo-strategy-kit template to enable backtesting."
        )
    if not symbol:
        if "resolve_symbol" in fns:
            return (
                "This strategy picks its contract dynamically at start through resolve_symbol(). "
                "Set a concrete SYMBOL constant in the file to backtest a specific contract."
            )
        return "This strategy does not set SYMBOL. Set SYMBOL at the top of the file and try again."
    if exchange not in VALID_EXCHANGES:
        return f"EXCHANGE {exchange!r} is not supported. Set a valid OpenAlgo exchange in the file."
    if interval not in SUPPORTED_INTERVALS:
        allowed = ", ".join(sorted(SUPPORTED_INTERVALS))
        return f"INTERVAL {interval!r} cannot be backtested. Use one of: {allowed}."
    return None


def inspect_strategy_file(
    strategy_path: Path, fallback_name: str, fallback_exchange: str
) -> StrategyBacktestInfo:
    """Inspect a strategy file statically without importing or executing it."""
    try:
        source_text = strategy_path.read_text(encoding="utf-8")
        tree = ast.parse(source_text, filename=str(strategy_path))
    except SyntaxError as exc:
        return _unparseable_info(
            fallback_name,
            fallback_exchange,
            f"Strategy file has a Python syntax error on line {exc.lineno}: {exc.msg}. "
            "Fix the error in the editor and save before backtesting.",
        )
    except OSError:
        return _unparseable_info(
            fallback_name,
            fallback_exchange,
            "Strategy file could not be read on disk. Re-upload the strategy and try again.",
        )

    consts = _literal_assignments(tree)
    fns = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    universe = _opt_symbol_tuple(consts, "BACKTEST_UNIVERSE") or _opt_symbol_tuple(consts, "UNIVERSE")
    symbol = (
        _opt_str(consts, "BACKTEST_SYMBOL")
        or _opt_str(consts, "SYMBOL")
        or (universe[0] if universe else "")
    ).upper()
    exchange = (
        _opt_str(consts, "BACKTEST_EXCHANGE")
        or _opt_str(consts, "EXCHANGE")
        or fallback_exchange
        or "NSE"
    ).upper()
    product = (_opt_str(consts, "PRODUCT") or "MIS").upper()
    interval = _opt_str(consts, "INTERVAL") or "5m"
    sides = (_opt_str(consts, "SIDES") or "long").lower()
    quantity = _opt_whole(consts, "QUANTITY") or 1
    lots = _opt_whole(consts, "LOTS")
    capital = _opt_num(consts, "CAPITAL") or 100000.0
    bt_days = _opt_whole(consts, "BACKTEST_DAYS") or 60
    src = _opt_str(consts, "BACKTEST_SOURCE")
    default_source = src if src in ("api", "db") else "api"

    reason = _refusal_reason(fns, consts, symbol, exchange, interval, universe)
    return StrategyBacktestInfo(
        can_backtest=reason is None,
        reason=reason,
        strategy_name=_opt_str(consts, "STRATEGY_NAME") or fallback_name,
        symbol=f"{len(universe)}-STOCK BASKET" if universe and len(universe) > 1 else symbol,
        exchange=exchange,
        product=product,
        interval=interval,
        quantity=max(1, quantity),
        lots=lots,
        sides=sides if sides in ("long", "short", "both") else "long",
        stop_loss_pct=_opt_num(consts, "STOP_LOSS_PCT"),
        stop_loss_points=_opt_num(consts, "STOP_LOSS_POINTS"),
        target_pct=_opt_num(consts, "TARGET_PCT"),
        target_points=_opt_num(consts, "TARGET_POINTS"),
        trail_pct=_opt_num(consts, "TRAIL_PCT"),
        trail_points=_opt_num(consts, "TRAIL_POINTS"),
        entry_start=_opt_str(consts, "ENTRY_START"),
        entry_end=_opt_str(consts, "ENTRY_END"),
        square_off=_opt_str(consts, "SQUARE_OFF"),
        max_loss_per_day=_opt_num(consts, "MAX_LOSS_PER_DAY"),
        max_trades_per_day=_opt_whole(consts, "MAX_TRADES_PER_DAY"),
        capital=capital if capital > 0 else 100000.0,
        backtest_days=max(1, min(bt_days, MAX_SPAN_DAYS)),
        default_source=default_source,
        universe=universe,
    )


def _unparseable_info(name: str, exchange: str, reason: str) -> StrategyBacktestInfo:
    return StrategyBacktestInfo(
        can_backtest=False,
        reason=reason,
        strategy_name=name,
        symbol="",
        exchange=exchange or "NSE",
        product="MIS",
        interval="5m",
        quantity=1,
        lots=None,
        sides="long",
        stop_loss_pct=None,
        stop_loss_points=None,
        target_pct=None,
        target_points=None,
        trail_pct=None,
        trail_points=None,
        entry_start=None,
        entry_end=None,
        square_off=None,
        max_loss_per_day=None,
        max_trades_per_day=None,
        capital=100000.0,
        backtest_days=60,
        default_source="api",
    )


def _parse_iso_date(raw: object, field_name: str) -> tuple[date | None, str | None]:
    if not isinstance(raw, str) or len(raw) != 10:
        return None, f"{field_name} must be a date in YYYY-MM-DD format."
    try:
        return date.fromisoformat(raw), None
    except ValueError:
        return None, f"{field_name} must be a valid calendar date in YYYY-MM-DD format."


def validate_backtest_payload(
    payload: object, info: StrategyBacktestInfo
) -> tuple[BacktestRequest | None, str | None]:
    """Validate the JSON request body strictly without type coercion."""
    if not isinstance(payload, dict):
        return None, "Request body must be a JSON object."

    source = payload.get("source", info.default_source)
    if not isinstance(source, str) or source not in ("api", "db"):
        return None, "Data source must be either 'api' (broker) or 'db' (Historify)."

    capital_raw = payload.get("capital")
    capital: float | None = None
    if capital_raw is not None:
        if (
            isinstance(capital_raw, bool)
            or not isinstance(capital_raw, int | float)
            or not math.isfinite(float(capital_raw))
            or float(capital_raw) <= 0
        ):
            return None, "Starting capital must be a finite positive number."
        capital = float(capital_raw)

    today = datetime.now(IST).date()
    end_raw = payload.get("end_date")
    if end_raw is None:
        end_dt = today
    else:
        parsed_end, err = _parse_iso_date(end_raw, "end_date")
        if parsed_end is None:
            return None, err
        end_dt = parsed_end

    start_raw = payload.get("start_date")
    if start_raw is not None:
        parsed_start, err = _parse_iso_date(start_raw, "start_date")
        if parsed_start is None:
            return None, err
        start_dt = parsed_start
    else:
        days_raw = payload.get("days", info.backtest_days)
        if isinstance(days_raw, bool) or not isinstance(days_raw, int) or days_raw < 1:
            return None, "Lookback days must be a positive whole number."
        if days_raw > MAX_SPAN_DAYS:
            return None, f"Lookback days cannot exceed {MAX_SPAN_DAYS}."
        start_dt = end_dt - timedelta(days=days_raw)

    if start_dt > end_dt:
        return None, "Start date must be on or before the end date."
    if (end_dt - start_dt).days > MAX_SPAN_DAYS:
        return None, f"Backtest range cannot exceed {MAX_SPAN_DAYS} days."

    return BacktestRequest(start_date=start_dt, end_date=end_dt, source=source, capital=capital), None


def resolve_lot_size(symbol: str, exchange: str, uses_lots: bool) -> tuple[int | None, str | None]:
    """Read lotsize from SymToken, failing closed whenever contract metadata is needed."""
    if exchange in INDEX_EXCHANGES:
        return 1, None
    row: SymToken | None = None
    try:
        row = (
            db_session.query(SymToken)
            .filter(SymToken.symbol == symbol, SymToken.exchange == exchange)
            .first()
        )
    except OperationalError as exc:
        if "no such table" not in str(exc).lower():
            logger.exception("Failed to read SymToken for %s:%s", exchange, symbol)
            return None, "Could not read instrument details from the database. Try again in a moment."
    except Exception:
        logger.exception("Failed to read SymToken for %s:%s", exchange, symbol)
        return None, "Could not read instrument details from the database. Try again in a moment."
    finally:
        db_session.remove()

    if row is not None and row.lotsize:
        try:
            lot = int(float(row.lotsize))
            if lot > 0:
                return lot, None
        except (TypeError, ValueError):
            pass

    if not uses_lots and exchange in CASH_EXCHANGES:
        return 1, None

    return (
        None,
        f"Instrument details for {symbol} ({exchange}) were not found. "
        "Download today's master contract on the Master Contract page and try again.",
    )


def _claim_slot() -> bool:
    global _active_backtests
    with _run_slot_lock:
        if _active_backtests >= MAX_CONCURRENT_BACKTESTS:
            return False
        _active_backtests += 1
        return True


def _release_slot() -> None:
    global _active_backtests
    with _run_slot_lock:
        _active_backtests = max(0, _active_backtests - 1)


def _wait_cooperatively(proc: subprocess.Popen[bytes], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return True
        time.sleep(0.05)
    return proc.poll() is not None


def _terminate_and_reap(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    if _wait_cooperatively(proc, 2.0):
        return
    try:
        proc.kill()
        _wait_cooperatively(proc, 1.0)
    except OSError:
        logger.debug("Process already exited during forced cleanup")


def _execute_worker(worker_input: dict[str, Any]) -> tuple[bool, dict[str, Any], int]:
    with tempfile.TemporaryDirectory(prefix="oa_py_bt_") as tmp_dir:
        tmp = Path(tmp_dir)
        in_path = tmp / "input.json"
        out_path = tmp / "output.json"
        log_path = tmp / "worker.log"
        in_path.write_text(json.dumps(worker_input), encoding="utf-8")

        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)

        with log_path.open("wb") as log_file:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "services.python_strategy_backtest_worker",
                    str(in_path),
                    str(out_path),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )

        try:
            finished = _wait_cooperatively(proc, WORKER_TIMEOUT_SECONDS)
            if not finished:
                _terminate_and_reap(proc)
                return (
                    False,
                    {
                        "status": "error",
                        "message": (
                            f"Backtest timed out after {int(WORKER_TIMEOUT_SECONDS)} seconds. "
                            "Check signals(df) for slow loops or test a shorter date range."
                        ),
                    },
                    504,
                )
        finally:
            _terminate_and_reap(proc)

        if out_path.is_file():
            result = json.loads(out_path.read_text(encoding="utf-8"))
            if result.get("status") == "success":
                return True, result, 200
            return False, result, 400

        tail = ""
        if log_path.is_file():
            tail = log_path.read_text(encoding="utf-8", errors="replace").strip()[-400:]
        logger.error("Strategy backtest worker exited cleanly=%s output=%s", proc.returncode, tail)
        return (
            False,
            {
                "status": "error",
                "message": (
                    "The strategy crashed while calculating signals. "
                    "Check your indicator inputs in the editor and try again."
                ),
            },
            400,
        )


def run_strategy_backtest(
    strategy_path: Path,
    info: StrategyBacktestInfo,
    req: BacktestRequest,
    auth: BacktestAuthContext,
) -> tuple[bool, dict[str, Any], int]:
    """Fetch history and replay the strategy in an isolated child process."""
    if not info.can_backtest:
        return False, {"status": "error", "message": info.reason or "Strategy cannot be backtested."}, 400

    if req.source == "api" and (not auth.auth_token or not auth.broker):
        return (
            False,
            {
                "status": "error",
                "message": (
                    "No active broker session found for fetching historical candles. "
                    "Log in to your broker, or switch the data source to Historify."
                ),
            },
            401,
        )

    primary_sym = info.universe[0] if info.universe else info.symbol
    lot_size, lot_err = resolve_lot_size(primary_sym, info.exchange, info.lots is not None)
    if lot_size is None:
        return False, {"status": "error", "message": lot_err}, 400

    if not _claim_slot():
        return (
            False,
            {
                "status": "error",
                "message": (
                    "Too many strategy backtests are running right now. "
                    "Wait a moment for the current run to finish and try again."
                ),
            },
            429,
        )

    try:
        universe_records: dict[str, list[dict[str, Any]]] | None = None
        if info.universe and len(info.universe) > 1:
            universe_records = {}
            last_err_msg = "Historical data could not be loaded."
            for sym in info.universe:
                ok_h, h_resp, h_code = get_history(
                    symbol=sym,
                    exchange=info.exchange,
                    interval=info.interval,
                    start_date=req.start_date.isoformat(),
                    end_date=req.end_date.isoformat(),
                    auth_token=auth.auth_token,
                    feed_token=auth.feed_token,
                    broker=auth.broker,
                    source=req.source,
                )
                if not ok_h:
                    last_err_msg = str(h_resp.get("message") or last_err_msg)
                    if h_code in (401, 403, 429):
                        return False, {"status": "error", "message": last_err_msg}, h_code
                    continue
                sym_recs = h_resp.get("data")
                if isinstance(sym_recs, list) and len(sym_recs) >= 30:
                    universe_records[sym] = sym_recs
            if not universe_records:
                return False, {"status": "error", "message": last_err_msg}, 404
            records = next(iter(universe_records.values()))
            display_symbol = f"{len(universe_records)}-STOCK BASKET"
        else:
            target_sym = info.universe[0] if info.universe else info.symbol
            ok_hist, hist_resp, hist_code = get_history(
                symbol=target_sym,
                exchange=info.exchange,
                interval=info.interval,
                start_date=req.start_date.isoformat(),
                end_date=req.end_date.isoformat(),
                auth_token=auth.auth_token,
                feed_token=auth.feed_token,
                broker=auth.broker,
                source=req.source,
            )
            if not ok_hist:
                raw_msg = str(hist_resp.get("message") or "Historical data could not be loaded.")
                return False, {"status": "error", "message": raw_msg}, hist_code

            records = hist_resp.get("data")
            if not isinstance(records, list) or len(records) < 30:
                return (
                    False,
                    {
                        "status": "error",
                        "message": (
                            f"Not enough {info.interval} bars were found for {target_sym} "
                            f"between {req.start_date} and {req.end_date}. "
                            "Widen the date range or download history in Historify."
                        ),
                    },
                    404,
                )
            display_symbol = target_sym

        worker_payload: dict[str, Any] = {
            "strategy_path": str(strategy_path.resolve()),
            "strategy_name": info.strategy_name,
            "symbol": display_symbol,
            "exchange": info.exchange,
            "interval": info.interval,
            "lot_size": lot_size,
            "capital": req.capital,
            "records": records,
        }
        if universe_records is not None:
            worker_payload["universe_records"] = universe_records

        ok_run, worker_resp, worker_code = _execute_worker(worker_payload)
        if ok_run and isinstance(worker_resp.get("data"), dict):
            worker_resp["data"]["start_date"] = req.start_date.isoformat()
            worker_resp["data"]["end_date"] = req.end_date.isoformat()
            worker_resp["data"]["source"] = req.source
        return ok_run, worker_resp, worker_code
    finally:
        _release_slot()
