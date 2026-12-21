"""Unit tests for Zscaler corporate proxy 307 cookie handshake in _BrokerClient."""

from __future__ import annotations

import httpx
import pytest

from utils.httpx_client import _PROXY_REAUTH_MESSAGE, _BrokerClient


def test_zscaler_cookie_handshake_completes_and_preserves_auth() -> None:
    seen_requests: list[tuple[str, str, str | None, str | None]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        auth = req.headers.get("authorization")
        cookie = req.headers.get("cookie")
        seen_requests.append((req.method, str(req.url), auth, cookie))

        # Initial broker GET without Zscaler cookie -> 307 to gateway.zscloud.net/_sm_ccik
        if req.url.host == "api-t1.fyers.in" and "_sm_byp" not in str(req.url) and not cookie:
            return httpx.Response(
                307,
                headers={
                    "Location": (
                        "https://gateway.zscloud.net:443/_sm_ccik?_ordtok=tok1"
                        f"&_orig_url={req.url}"
                    )
                },
            )

        # Hop 1 on gateway.zscloud.net -> must NOT carry broker Authorization header!
        if req.url.host == "gateway.zscloud.net":
            assert auth is None
            return httpx.Response(
                307,
                headers={
                    "Location": "https://api-t1.fyers.in/data/history?_sm_byp=1",
                    "Set-Cookie": "_sm_au_d=zs_domain_tok; Path=/; Secure",
                },
            )

        # Hop 2 on api-t1.fyers.in?_sm_byp=1 -> plants host cookie and redirects to clean URL
        if req.url.host == "api-t1.fyers.in" and "_sm_byp" in str(req.url):
            assert auth is None
            return httpx.Response(
                307,
                headers={
                    "Location": "https://api-t1.fyers.in/data/history?symbol=NSE%3ARELIANCE-EQ",
                    "Set-Cookie": "_sm_au_c=zs_host_cookie; Domain=api-t1.fyers.in; Path=/; Secure",
                },
            )

        # Final replayed broker GET -> carries BOTH Authorization AND planted Zscaler cookie!
        assert auth == "APP:SECRET_TOKEN"
        assert cookie is not None and "_sm_au_c=zs_host_cookie" in cookie
        return httpx.Response(200, json={"s": "ok", "candles": [[1700000000, 1, 2, 0.5, 1.5, 100]]})

    client = _BrokerClient(transport=httpx.MockTransport(handler))
    try:
        resp = client.get(
            "https://api-t1.fyers.in/data/history?symbol=NSE%3ARELIANCE-EQ",
            headers={"Authorization": "APP:SECRET_TOKEN"},
        )
        assert resp.status_code == 200
        assert resp.json()["s"] == "ok"
        assert len(seen_requests) == 4
    finally:
        client.close()


def test_zscaler_expired_sso_raises_clear_proxy_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "api-t1.fyers.in":
            return httpx.Response(
                307,
                headers={"Location": "https://gateway.zscloud.net:443/_sm_ccik?_ordtok=expired"},
            )
        # Redirects to interactive SAML IDP (e.g. Microsoft Entra ID)
        return httpx.Response(
            302,
            headers={"Location": "https://login.microsoftonline.com/tenant/saml2"},
        )

    client = _BrokerClient(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(httpx.ProxyError) as exc_info:
            client.get(
                "https://api-t1.fyers.in/data/history?symbol=NSE%3ARELIANCE-EQ",
                headers={"Authorization": "APP:SECRET_TOKEN"},
            )
        assert _PROXY_REAUTH_MESSAGE in str(exc_info.value)
    finally:
        client.close()


def test_post_write_never_replays_on_zscaler_redirect() -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            307,
            headers={"Location": "https://gateway.zscloud.net:443/_sm_ccik?_ordtok=tok"},
        )

    client = _BrokerClient(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(httpx.ProxyError):
            client.post(
                "https://api-t1.fyers.in/api/v3/orders/sync",
                headers={"Authorization": "APP:SECRET_TOKEN"},
                json={"symbol": "NSE:RELIANCE-EQ", "qty": 1},
            )
        assert calls == 1
    finally:
        client.close()
