"""Merge OS-trusted TLS root/intermediate CAs with certifi on Windows.

Corporate Windows networks with TLS inspection (such as Zscaler, Netskope or an
enterprise root CA) install their issuing certificates in the Windows OS
Certificate Store rather than Python's static ``certifi`` bundle. Without those
certificates, ``httpx``, ``requests`` and ``websocket-client`` fail every broker
HTTPS/WSS handshake with ``CERTIFICATE_VERIFY_FAILED: unable to get local issuer
certificate``.

On Windows, when the operator has not explicitly set ``SSL_CERT_FILE`` or
``REQUESTS_CA_BUNDLE``, this module exports a content-addressed PEM bundle
combining ``certifi`` with server-auth-trusted X.509 certificates from Windows
``ROOT`` and ``CA`` stores, excluding explicitly distrusted roots.
"""

from __future__ import annotations

import hashlib
import os
import ssl
import sys
import tempfile
import uuid
import warnings
from pathlib import Path

import certifi
from cryptography import x509

SERVER_AUTH_EKU_OID = "1.3.6.1.5.5.7.3.1"
DISTRUSTED_SUBJECT_SUBSTRINGS = ("emSign ECC Root CA - G3",)
CA_ENV_VARS = (
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "WEBSOCKET_CLIENT_CA_BUNDLE",
)


def _is_trusted_for_tls_server(trust: bool | set[str] | frozenset[str]) -> bool:
    if trust is True:
        return True
    if trust is False:
        return False
    return SERVER_AUTH_EKU_OID in trust


def _is_distrusted_cert(der_bytes: bytes) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cert = x509.load_der_x509_certificate(der_bytes)
        subject = cert.subject.rfc4514_string()
    except Exception:
        return True
    return any(blocked in subject for blocked in DISTRUSTED_SUBJECT_SUBSTRINGS)


def collect_windows_ca_ders() -> list[bytes]:
    """Read unique server-trusted DER certificates from Windows ROOT and CA stores."""
    if sys.platform != "win32" or not hasattr(ssl, "enum_certificates"):
        return []

    seen_digests: set[bytes] = set()
    collected: list[bytes] = []
    for store_name in ("ROOT", "CA"):
        try:
            entries = ssl.enum_certificates(store_name)
        except OSError:
            continue
        for cert_bytes, encoding, trust in entries:
            if encoding != "x509_asn" or not _is_trusted_for_tls_server(trust):
                continue
            digest = hashlib.sha256(cert_bytes).digest()
            if digest in seen_digests or _is_distrusted_cert(cert_bytes):
                continue
            seen_digests.add(digest)
            collected.append(cert_bytes)
    return collected


def build_combined_ca_bundle(extra_ders: list[bytes] | None = None) -> str:
    """Return path to a PEM bundle combining certifi with Windows OS CA certs."""
    base_pem_path = Path(certifi.where())
    ders = collect_windows_ca_ders() if extra_ders is None else extra_ders
    if not ders:
        return str(base_pem_path)

    base_bytes = base_pem_path.read_bytes()
    hasher = hashlib.sha256(base_bytes)
    for der in sorted(ders):
        hasher.update(der)
    bundle_hash = hasher.hexdigest()[:16]

    target_dir = Path(tempfile.gettempdir())
    bundle_path = target_dir / f"openalgo_ca_bundle_{bundle_hash}.pem"
    if bundle_path.is_file() and bundle_path.stat().st_size > len(base_bytes):
        return str(bundle_path)

    pem_blocks = [base_bytes.decode("ascii", errors="ignore").rstrip()]
    for der in ders:
        pem_blocks.append(ssl.DER_cert_to_PEM_cert(der).rstrip())
    combined_text = "\n\n".join(pem_blocks) + "\n"

    tmp_path = target_dir / f"openalgo_ca_bundle_{bundle_hash}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(combined_text, encoding="ascii")
        os.replace(tmp_path, bundle_path)
    except OSError:
        return str(base_pem_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return str(bundle_path)


def configure_windows_ca_bundle() -> str | None:
    """Export combined CA bundle path to standard TLS env vars on Windows if unset."""
    if sys.platform != "win32":
        return None
    existing = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    if existing and Path(existing).is_file():
        for var in CA_ENV_VARS:
            os.environ.setdefault(var, existing)
        return existing

    bundle = build_combined_ca_bundle()
    for var in CA_ENV_VARS:
        os.environ.setdefault(var, bundle)
    return bundle
