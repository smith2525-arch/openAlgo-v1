"""Unit tests for Windows OS CA bundle merging (utils/system_ca_bundle.py)."""

from __future__ import annotations

import datetime
import os
import ssl
from pathlib import Path
from unittest.mock import patch

import certifi
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from utils import system_ca_bundle


def _make_self_signed_der(common_name: str) -> bytes:
    key = ec.generate_private_key(ec.SECP256R1())
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.DER)


def test_is_trusted_for_tls_server_variants() -> None:
    assert system_ca_bundle._is_trusted_for_tls_server(True) is True
    assert system_ca_bundle._is_trusted_for_tls_server(False) is False
    assert (
        system_ca_bundle._is_trusted_for_tls_server({system_ca_bundle.SERVER_AUTH_EKU_OID})
        is True
    )
    assert system_ca_bundle._is_trusted_for_tls_server({"1.3.6.1.5.5.7.3.4"}) is False


def test_distrusted_cert_detection() -> None:
    allowed_der = _make_self_signed_der("Enterprise Inspection Root CA")
    blocked_der = _make_self_signed_der("emSign ECC Root CA - G3")

    assert system_ca_bundle._is_distrusted_cert(allowed_der) is False
    assert system_ca_bundle._is_distrusted_cert(blocked_der) is True
    assert system_ca_bundle._is_distrusted_cert(b"not-a-valid-der-cert") is True


def test_collect_windows_ca_ders_dedupes_and_filters() -> None:
    corp_der = _make_self_signed_der("Cognizant Enterprise Root CA")
    blocked_der = _make_self_signed_der("emSign ECC Root CA - G3")
    email_only_der = _make_self_signed_der("Email Only CA")

    fake_stores = {
        "ROOT": [
            (corp_der, "x509_asn", True),
            (blocked_der, "x509_asn", True),
            (email_only_der, "x509_asn", {"1.3.6.1.5.5.7.3.4"}),
            (b"pkcs7-blob", "pkcs_7_asn", True),
        ],
        "CA": [
            (corp_der, "x509_asn", {system_ca_bundle.SERVER_AUTH_EKU_OID}),
        ],
    }

    with (
        patch.object(system_ca_bundle.sys, "platform", "win32"),
        patch.object(
            system_ca_bundle.ssl,
            "enum_certificates",
            side_effect=lambda name: fake_stores[name],
            create=True,
        ),
    ):
        result = system_ca_bundle.collect_windows_ca_ders()

    assert result == [corp_der]


def test_build_combined_ca_bundle_writes_valid_pem(tmp_path: Path) -> None:
    corp_der = _make_self_signed_der("Test Corporate Root CA")
    corp_pem = ssl.DER_cert_to_PEM_cert(corp_der).strip()

    with patch.object(system_ca_bundle.tempfile, "gettempdir", return_value=str(tmp_path)):
        bundle_path = system_ca_bundle.build_combined_ca_bundle(extra_ders=[corp_der])

    written = Path(bundle_path)
    assert written.is_file()
    assert written.parent == tmp_path
    content = written.read_text(encoding="ascii")
    assert corp_pem in content
    assert written.stat().st_size > Path(certifi.where()).stat().st_size

    ctx = ssl.create_default_context(cafile=str(written))
    assert ctx.cert_store_stats()["x509_ca"] > 0


def test_configure_windows_ca_bundle_sets_and_respects_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in system_ca_bundle.CA_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    corp_der = _make_self_signed_der("Test Corporate Root CA")
    monkeypatch.setattr(system_ca_bundle.sys, "platform", "win32")
    monkeypatch.setattr(system_ca_bundle, "collect_windows_ca_ders", lambda: [corp_der])
    monkeypatch.setattr(system_ca_bundle.tempfile, "gettempdir", lambda: str(tmp_path))

    bundle = system_ca_bundle.configure_windows_ca_bundle()
    assert bundle is not None
    for var in system_ca_bundle.CA_ENV_VARS:
        assert os.environ[var] == bundle

    # Explicit operator override is preserved across all CA env vars
    custom_bundle = tmp_path / "custom.pem"
    custom_bundle.write_text("-----BEGIN CERTIFICATE-----\n-----END CERTIFICATE-----\n")
    for var in system_ca_bundle.CA_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("SSL_CERT_FILE", str(custom_bundle))

    preserved = system_ca_bundle.configure_windows_ca_bundle()
    assert preserved == str(custom_bundle)
    assert os.environ["REQUESTS_CA_BUNDLE"] == str(custom_bundle)
