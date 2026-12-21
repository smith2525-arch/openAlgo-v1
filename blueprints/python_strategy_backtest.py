"""Backtest routes for hosted /python strategies.

Provides ``GET /python/api/strategy/<strategy_id>/backtest`` to inspect whether
an uploaded strategy supports bar-replay backtesting and read its configured
defaults, and ``POST /python/api/strategy/<strategy_id>/backtest/run`` to run
the replay out-of-process against broker or Historify OHLCV data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import Blueprint, jsonify, request, session
from flask.typing import ResponseReturnValue

import blueprints.python_strategy as py_host
from database.auth_db import get_auth_token, get_feed_token
from services.python_strategy_backtest_service import (
    BacktestAuthContext,
    inspect_strategy_file,
    run_strategy_backtest,
    validate_backtest_payload,
)
from utils.logging import get_logger
from utils.session import check_session_validity

logger = get_logger(__name__)

python_strategy_backtest_bp = Blueprint(
    "python_strategy_backtest_bp",
    __name__,
    url_prefix="/python",
)


def _resolve_strategy_file(config: dict[str, Any]) -> Path | None:
    """Resolve the strategy file path safely inside STRATEGIES_DIR."""
    base_dir = py_host.STRATEGIES_DIR.resolve()
    file_name = config.get("file_name")
    raw_file_path = config.get("file_path")

    candidate: Path | None = None
    if isinstance(file_name, str) and file_name.strip():
        candidate = (base_dir / file_name.strip()).resolve()
        if not candidate.is_relative_to(base_dir):
            return None
    elif isinstance(raw_file_path, str) and raw_file_path.strip():
        candidate = Path(raw_file_path.strip()).resolve()
        if not candidate.is_relative_to(base_dir):
            return None

    if candidate is None or not candidate.is_file():
        return None
    return candidate


def _owned_strategy(strategy_id: str) -> tuple[dict[str, Any] | None, Path | None, ResponseReturnValue | None]:
    user_id = session.get("user")
    if not user_id:
        return None, None, (jsonify({"status": "error", "message": "Your session has expired. Log in again."}), 401)

    is_owner, owner_or_error = py_host.verify_strategy_ownership(
        strategy_id, user_id, return_config=True
    )
    if not is_owner:
        return None, None, owner_or_error

    config: dict[str, Any] = dict(owner_or_error)
    strategy_path = _resolve_strategy_file(config)
    if strategy_path is None:
        return (
            None,
            None,
            (
                jsonify(
                    {
                        "status": "error",
                        "message": "Strategy file was not found on disk. Re-upload the strategy and try again.",
                    }
                ),
                404,
            ),
        )
    return config, strategy_path, None


@python_strategy_backtest_bp.route("/api/strategy/<strategy_id>/backtest", methods=["GET"])
@check_session_validity
def api_get_strategy_backtest_info(strategy_id: str) -> ResponseReturnValue:
    """Return static backtest readiness and default settings for one strategy."""
    config, strategy_path, err = _owned_strategy(strategy_id)
    if err is not None or config is None or strategy_path is None:
        return err  # type: ignore[return-value]

    fallback_name = str(config.get("name") or strategy_path.stem)
    fallback_exchange = py_host.normalize_exchange(config.get("exchange"))
    info = inspect_strategy_file(strategy_path, fallback_name, fallback_exchange)
    return jsonify({"status": "success", "data": info.to_dict()})


@python_strategy_backtest_bp.route("/api/strategy/<strategy_id>/backtest/run", methods=["POST"])
@check_session_validity
def api_run_strategy_backtest(strategy_id: str) -> ResponseReturnValue:
    """Run an isolated historical backtest for one strategy."""
    config, strategy_path, err = _owned_strategy(strategy_id)
    if err is not None or config is None or strategy_path is None:
        return err  # type: ignore[return-value]

    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return (
            jsonify({"status": "error", "message": "Request body must be a JSON object."}),
            400,
        )

    fallback_name = str(config.get("name") or strategy_path.stem)
    fallback_exchange = py_host.normalize_exchange(config.get("exchange"))
    info = inspect_strategy_file(strategy_path, fallback_name, fallback_exchange)
    if not info.can_backtest:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": info.reason or "This strategy cannot be backtested.",
                }
            ),
            400,
        )

    req, validation_err = validate_backtest_payload(body, info)
    if req is None:
        return jsonify({"status": "error", "message": validation_err}), 400

    user_id = str(session.get("user") or "")
    broker = session.get("broker") if req.source == "api" else None
    auth_token = get_auth_token(user_id) if req.source == "api" else None
    feed_token = get_feed_token(user_id) if req.source == "api" else None

    _, response_data, status_code = run_strategy_backtest(
        strategy_path=strategy_path,
        info=info,
        req=req,
        auth=BacktestAuthContext(
            auth_token=auth_token,
            feed_token=feed_token,
            broker=str(broker) if broker else None,
        ),
    )
    return jsonify(response_data), status_code
