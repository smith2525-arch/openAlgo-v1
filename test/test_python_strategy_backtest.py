"""Tests for hosted /python strategy backtest inspection, validation and worker replay."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from flask import Flask

import blueprints.python_strategy as py_host
from blueprints.python_strategy_backtest import python_strategy_backtest_bp
from services import python_strategy_backtest_service as bt_service

IST = ZoneInfo("Asia/Kolkata")

VALID_STRATEGY_CODE = '''
SYMBOL = "SBIN"
EXCHANGE = "NSE"
PRODUCT = "MIS"
INTERVAL = "5m"
QUANTITY = 10
SIDES = "long"
STOP_LOSS_PCT = 1.0
TARGET_PCT = 2.0
ENTRY_START = "09:30"
ENTRY_END = "14:55"
SQUARE_OFF = "15:00"
CAPITAL = 100000
BACKTEST_DAYS = 60

import pandas as pd

def signals(df):
    fast = df["close"].ewm(span=5, adjust=False).mean()
    slow = df["close"].ewm(span=15, adjust=False).mean()
    prev_fast = fast.shift(1)
    prev_slow = slow.shift(1)
    return pd.DataFrame(
        {
            "long_entry": (fast > slow) & (prev_fast <= prev_slow),
            "long_exit": (fast < slow) & (prev_fast >= prev_slow),
        },
        index=df.index,
    )
'''

LOOKAHEAD_STRATEGY_CODE = '''
SYMBOL = "SBIN"
EXCHANGE = "NSE"
PRODUCT = "MIS"
INTERVAL = "5m"
QUANTITY = 10
SIDES = "long"
STOP_LOSS_PCT = 1.0

import pandas as pd

def signals(df):
    future_jump = df["close"].shift(-3) > df["close"]
    return pd.DataFrame({"long_entry": future_jump, "long_exit": ~future_jump}, index=df.index)
'''

LEGACY_LOOP_CODE = '''
import time
while True:
    time.sleep(60)
'''


def _synthetic_records(bars: int = 160) -> list[dict[str, Any]]:
    idx = pd.date_range("2026-12-10 09:15", periods=bars, freq="5min", tz=IST)
    wave = 800.0 + 18.0 * np.sin(np.linspace(0, 8 * np.pi, bars))
    records: list[dict[str, Any]] = []
    for pos, stamp in enumerate(idx):
        px = float(wave[pos])
        records.append(
            {
                "timestamp": int(stamp.timestamp()),
                "open": round(px - 0.5, 2),
                "high": round(px + 2.5, 2),
                "low": round(px - 2.5, 2),
                "close": round(px, 2),
                "volume": 12000,
                "oi": 0,
            }
        )
    return records


def test_inspect_strategy_file_detects_signals_and_settings(tmp_path: Path):
    strat = tmp_path / "sbin_ema.py"
    strat.write_text(VALID_STRATEGY_CODE, encoding="utf-8")

    info = bt_service.inspect_strategy_file(strat, "Fallback Name", "NSE")
    assert info.can_backtest is True
    assert info.reason is None
    assert info.symbol == "SBIN"
    assert info.exchange == "NSE"
    assert info.interval == "5m"
    assert info.quantity == 10
    assert info.sides == "long"
    assert info.stop_loss_pct == 1.0
    assert info.target_pct == 2.0
    assert info.square_off == "15:00"


def test_inspect_strategy_file_refuses_legacy_loop_without_executing(tmp_path: Path):
    # If executed rather than parsed, the infinite loop would hang forever.
    strat = tmp_path / "legacy.py"
    strat.write_text(LEGACY_LOOP_CODE, encoding="utf-8")

    info = bt_service.inspect_strategy_file(strat, "Legacy Loop", "NSE")
    assert info.can_backtest is False
    assert info.reason is not None
    assert "signals(df)" in info.reason


@pytest.mark.parametrize(
    "bad_payload",
    [
        "not-an-object",
        [],
        {"source": "unknown"},
        {"source": "db", "days": True},
        {"source": "db", "days": 0},
        {"source": "db", "capital": False},
        {"source": "db", "capital": -500},
        {"source": "db", "start_date": "2026-12-15", "end_date": "2026-12-01"},
    ],
)
def test_validate_backtest_payload_rejects_invalid_types_and_ranges(
    tmp_path: Path, bad_payload: object
):
    strat = tmp_path / "sbin_ema.py"
    strat.write_text(VALID_STRATEGY_CODE, encoding="utf-8")
    info = bt_service.inspect_strategy_file(strat, "SBIN", "NSE")

    req, err = bt_service.validate_backtest_payload(bad_payload, info)
    assert req is None
    assert err is not None


def test_resolve_lot_size_fails_closed_for_fno_without_master_contract():
    lot, err = bt_service.resolve_lot_size("NIFTY30DEC26FUT", "NFO", uses_lots=True)
    assert lot is None
    assert err is not None
    assert "master contract" in err.lower()


def test_run_strategy_backtest_executes_in_subprocess_and_flags_lookahead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    records = _synthetic_records(160)
    monkeypatch.setattr(
        bt_service,
        "get_history",
        lambda **_kwargs: (True, {"status": "success", "data": records}, 200),
    )

    clean_path = tmp_path / "clean.py"
    clean_path.write_text(VALID_STRATEGY_CODE, encoding="utf-8")
    clean_info = bt_service.inspect_strategy_file(clean_path, "Clean EMA", "NSE")
    req, err = bt_service.validate_backtest_payload(
        {"source": "db", "start_date": "2026-12-01", "end_date": "2026-12-15", "capital": 100000},
        clean_info,
    )
    assert req is not None and err is None

    ok, resp, code = bt_service.run_strategy_backtest(
        clean_path,
        clean_info,
        req,
        bt_service.BacktestAuthContext(auth_token=None, feed_token=None, broker=None),
    )
    assert ok is True
    assert code == 200
    data = resp["data"]
    assert data["symbol"] == "SBIN"
    assert data["bars_count"] == 160
    assert data["lookahead_warning"] is None
    assert data["total_trades"] >= 1
    assert len(data["equity_curve"]) > 0

    cheat_path = tmp_path / "cheat.py"
    cheat_path.write_text(LOOKAHEAD_STRATEGY_CODE, encoding="utf-8")
    cheat_info = bt_service.inspect_strategy_file(cheat_path, "Cheat", "NSE")
    ok_cheat, resp_cheat, _ = bt_service.run_strategy_backtest(
        cheat_path,
        cheat_info,
        req,
        bt_service.BacktestAuthContext(auth_token=None, feed_token=None, broker=None),
    )
    assert ok_cheat is True
    assert resp_cheat["data"]["lookahead_warning"] is not None


def test_blueprint_routes_enforce_ownership_and_return_backtest_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rollover_half_a_day_away: None
):
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    strat_file = scripts_dir / "strat1.py"
    strat_file.write_text(VALID_STRATEGY_CODE, encoding="utf-8")

    monkeypatch.setattr(py_host, "STRATEGIES_DIR", scripts_dir)
    monkeypatch.setattr(
        py_host,
        "STRATEGY_CONFIGS",
        {
            "strat1": {
                "name": "SBIN EMA Test",
                "file_name": "strat1.py",
                "file_path": str(strat_file),
                "exchange": "NSE",
                "user_id": "alice",
            }
        },
    )
    monkeypatch.setattr(
        bt_service,
        "get_history",
        lambda **_kwargs: (True, {"status": "success", "data": _synthetic_records(150)}, 200),
    )

    app = Flask(__name__)
    app.secret_key = "x" * 64
    app.register_blueprint(python_strategy_backtest_bp)

    client = app.test_client()
    with client.session_transaction() as sess:
        sess["user"] = "bob"
        sess["logged_in"] = True
        sess["login_time"] = datetime.now(IST).isoformat()

    forbidden = client.get("/python/api/strategy/strat1/backtest")
    assert forbidden.status_code == 403

    with client.session_transaction() as sess:
        sess["user"] = "alice"

    info_res = client.get("/python/api/strategy/strat1/backtest")
    assert info_res.status_code == 200
    assert info_res.get_json()["data"]["can_backtest"] is True

    bad_body = client.post("/python/api/strategy/strat1/backtest/run", data="plain-text")
    assert bad_body.status_code == 400

    run_res = client.post(
        "/python/api/strategy/strat1/backtest/run",
        json={"source": "db", "days": 30, "capital": 100000},
    )
    assert run_res.status_code == 200
    body = run_res.get_json()
    assert body["status"] == "success"
    assert body["data"]["symbol"] == "SBIN"


def test_custom_options_backtest_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code = '''
SYMBOL = "NIFTY"
EXCHANGE = "NFO"
BACKTEST_SYMBOL = "NIFTY"
BACKTEST_EXCHANGE = "NSE_INDEX"
PRODUCT = "MIS"
INTERVAL = "5m"
LOTS = 1
QUANTITY = 65
CAPITAL = 25000

def run_live():
    pass

def simulate_custom_backtest(bars, cfg):
    ts0 = bars.index[10].isoformat()
    ts1 = bars.index[20].isoformat()
    trades = [{
        "entry_time": ts0,
        "exit_time": ts1,
        "side": "BUY 24500 CE",
        "quantity": 65,
        "entry": 200.0,
        "exit": 260.0,
        "gross_pnl": 3900.0,
        "charges": 65.0,
        "net_pnl": 3835.0,
        "reason": "target",
    }]
    curve = [(ts, cfg.capital + (3835.0 if i >= 20 else 0.0), 10 <= i < 20) for i, ts in enumerate(bars.index)]
    return trades, curve, None
'''
    strat = tmp_path / "nifty_opt.py"
    strat.write_text(code, encoding="utf-8")
    info = bt_service.inspect_strategy_file(strat, "Nifty Opt", "NFO")
    assert info.can_backtest is True
    assert info.symbol == "NIFTY"
    assert info.exchange == "NSE_INDEX"

    monkeypatch.setattr(
        bt_service,
        "get_history",
        lambda **_kw: (True, {"status": "success", "data": _synthetic_records(120)}, 200),
    )
    req = bt_service.BacktestRequest(
        start_date=datetime(2026, 11, 1).date(),
        end_date=datetime(2026, 12, 15).date(),
        source="db",
        capital=25000.0,
    )
    ok, payload, status = bt_service.run_strategy_backtest(
        strat, info, req, bt_service.BacktestAuthContext(None, None, None)
    )
    assert ok is True
    assert status == 200
    assert payload["data"]["net_pnl"] == 3835.0
    assert payload["data"]["trades"][0]["side"] == "BUY 24500 CE"


def test_universe_multi_stock_basket_backtest_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code = '''
UNIVERSE = ("SHRIRAMFIN", "TRENT", "RELIANCE")
EXCHANGE = "NSE"
PRODUCT = "MIS"
INTERVAL = "15m"
QUANTITY = 1
CAPITAL = 100000

def run_live():
    pass

def simulate_custom_backtest(bars, cfg, universe_bars=None):
    assert universe_bars is not None
    assert set(universe_bars.keys()) == {"SHRIRAMFIN", "TRENT", "RELIANCE"}
    ts0 = bars.index[5].isoformat()
    ts1 = bars.index[15].isoformat()
    trades = [{
        "entry_time": ts0,
        "exit_time": ts1,
        "side": "BUY SHRIRAMFIN",
        "quantity": 40,
        "entry": 1000.0,
        "exit": 1035.0,
        "gross_pnl": 1400.0,
        "charges": 62.0,
        "net_pnl": 1338.0,
        "reason": "target",
    }]
    curve = [(ts, cfg.capital + (1338.0 if i >= 15 else 0.0), 5 <= i < 15) for i, ts in enumerate(bars.index)]
    return trades, curve, None
'''
    strat = tmp_path / "basket.py"
    strat.write_text(code, encoding="utf-8")
    info = bt_service.inspect_strategy_file(strat, "Basket", "NSE")
    assert info.can_backtest is True
    assert info.symbol == "3-STOCK BASKET"
    assert info.universe == ("SHRIRAMFIN", "TRENT", "RELIANCE")

    fetched: list[str] = []

    def fake_hist(**kw: Any) -> tuple[bool, dict[str, Any], int]:
        fetched.append(str(kw["symbol"]))
        return True, {"status": "success", "data": _synthetic_records(100)}, 200

    monkeypatch.setattr(bt_service, "get_history", fake_hist)
    req = bt_service.BacktestRequest(
        start_date=datetime(2026, 11, 1).date(),
        end_date=datetime(2026, 12, 15).date(),
        source="db",
        capital=100000.0,
    )
    ok, payload, status = bt_service.run_strategy_backtest(
        strat, info, req, bt_service.BacktestAuthContext(None, None, None)
    )
    assert ok is True
    assert status == 200
    assert fetched == ["SHRIRAMFIN", "TRENT", "RELIANCE"]
    assert payload["data"]["symbol"] == "3-STOCK BASKET"
    assert payload["data"]["net_pnl"] == 1338.0
    assert payload["data"]["trades"][0]["side"] == "BUY SHRIRAMFIN"


def test_worker_filters_weekend_special_sessions_for_non_crypto() -> None:
    from services.python_strategy_backtest_worker import _records_to_bars

    # Friday Dec 11, Saturday Dec 12 (DR test), Sunday Dec 13 (Muhurat/Budget), Monday Dec 14 2026
    stamps = [
        datetime(2026, 12, 11, 10, 0, tzinfo=IST),
        datetime(2026, 12, 12, 10, 0, tzinfo=IST),
        datetime(2026, 12, 13, 14, 30, tzinfo=IST),
        datetime(2026, 12, 14, 10, 0, tzinfo=IST),
    ]
    recs = [
        {"timestamp": int(ts.timestamp()), "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 1000}
        for ts in stamps
    ]
    nse_bars = _records_to_bars(recs, "15m", "NSE")
    assert len(nse_bars) == 2
    assert all(ts.weekday() < 5 for ts in nse_bars.index)

    crypto_bars = _records_to_bars(recs, "15m", "CRYPTO")
    assert len(crypto_bars) == 4
