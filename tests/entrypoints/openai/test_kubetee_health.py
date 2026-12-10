# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""L1 tests for KubeTEE strict-mTLS serving: the health-only listener
(``--health-only-port``) and the TLS 1.3 minimum on the API listener.

The module is loaded by file path so the tests need only uvicorn, FastAPI and
cryptography, not vLLM or torch. The end-to-end case runs a real Uvicorn mTLS
listener with the TLS keyword arguments vLLM's ``serve_http`` forwards
(``ssl_keyfile``, ``ssl_certfile``, ``ssl_ca_certs``, ``ssl_cert_reqs``, plus
``mtls_uvicorn_kwargs``) next to the health-only listener, on loopback sockets.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import importlib.util
import json
import socket
import ssl
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_MODULE_PATH = Path(__file__).resolve().parents[3] / "vllm_omni/entrypoints/openai/kubetee_health.py"


@pytest.fixture
def kh():
    spec = importlib.util.spec_from_file_location("kubetee_health_under_test", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _args(**overrides):
    values = dict(
        health_only_port=8000,
        port=8443,
        host="127.0.0.1",
        uds=None,
        ssl_certfile="/certs/tls.crt",
        ssl_keyfile="/certs/tls.key",
        ssl_ca_certs="/certs/ca.pem",
        ssl_cert_reqs=int(ssl.CERT_REQUIRED),
        headless=False,
        api_server_count=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


# --------------------------------------------------------------- validation


def test_validate_accepts_strict_mtls(kh):
    kh.validate_health_only_args(_args())
    kh.validate_health_only_args(_args(api_server_count=1))


def test_validate_noop_without_port(kh):
    kh.validate_health_only_args(_args(health_only_port=None, ssl_cert_reqs=0, ssl_ca_certs=None))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"health_only_port": 0}, "between 1 and 65535"),
        ({"health_only_port": 65536}, "between 1 and 65535"),
        ({"health_only_port": 8443}, "must differ from --port"),
        ({"uds": "/tmp/api.sock"}, "--uds"),
        ({"ssl_cert_reqs": int(ssl.CERT_NONE)}, "--ssl-cert-reqs 2"),
        ({"ssl_cert_reqs": int(ssl.CERT_OPTIONAL)}, "--ssl-cert-reqs 2"),
        ({"ssl_ca_certs": None}, "--ssl-cert-reqs 2"),
        ({"ssl_certfile": None}, "--ssl-cert-reqs 2"),
        ({"ssl_keyfile": None}, "--ssl-cert-reqs 2"),
        ({"headless": True}, "--headless"),
        ({"api_server_count": 2}, "single API server"),
    ],
)
def test_validate_rejects(kh, overrides, message):
    with pytest.raises(ValueError, match=message):
        kh.validate_health_only_args(_args(**overrides))


# ------------------------------------------------------------- TLS 1.3 kwargs


def test_mtls_uvicorn_kwargs_only_in_strict_mtls(kh):
    assert kh.mtls_uvicorn_kwargs(_args()) == {"ssl_context_factory": kh.tls13_context_factory}
    assert kh.mtls_uvicorn_kwargs(_args(health_only_port=None)) == {"ssl_context_factory": kh.tls13_context_factory}
    for overrides in (
        {"ssl_cert_reqs": int(ssl.CERT_OPTIONAL)},
        {"ssl_cert_reqs": None},
        {"ssl_ca_certs": None},
        {"ssl_certfile": None},
    ):
        assert kh.mtls_uvicorn_kwargs(_args(**overrides)) == {}


def test_tls13_context_factory_sets_the_minimum(kh):
    base = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    assert kh.tls13_context_factory(None, lambda: base) is base
    assert base.minimum_version == ssl.TLSVersion.TLSv1_3


# ------------------------------------------------------- the health listener


def _api_app(health_status: int = 200) -> FastAPI:
    """Stand-in for the API app: its /health reports what it received."""
    app = FastAPI()
    app.state.server = SimpleNamespace(started=True, should_exit=False)
    app.state.health_calls = 0

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        request.app.state.health_calls += 1
        return JSONResponse(
            {
                "status": "healthy" if health_status == 200 else "unhealthy",
                "query": request.url.query,
                "headers": sorted(request.headers.keys()),
            },
            status_code=health_status,
        )

    @app.get("/v1/models")
    async def models() -> dict:
        return {"data": []}

    @app.get("/kubetee/evidence")
    async def evidence() -> dict:
        return {"quote": "must never be reachable here"}

    return app


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _exchange(port: int, data: bytes, timeout: float = 5.0) -> bytes:
    """Send ``data``; return everything received until the peer closes."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(data)
        await writer.drain()
        return await asyncio.wait_for(reader.read(), timeout)
    except ConnectionError:
        return b""
    finally:
        writer.close()


def _get(path: str, method: str = "GET", extra: str = "") -> bytes:
    return f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n{extra}Connection: close\r\n\r\n".encode()


async def _wait_until(predicate, timeout: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.02)


@contextlib.asynccontextmanager
async def _listening(kh, app):
    port = _free_port()
    async with kh.health_only_listener(app, _args(health_only_port=port, port=_free_port())) as server:
        await _wait_until(lambda: server.started)
        yield port, server


async def test_get_health_is_forwarded_with_a_fixed_scope(kh):
    app = _api_app()
    async with _listening(kh, app) as (port, _):
        data = await _exchange(
            port,
            _get("/health", extra="Authorization: Bearer x\r\nX-Forwarded-For: 10.0.0.1\r\nOrigin: https://evil\r\n"),
        )
    head, _, body = data.partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 200 OK")
    assert b"connection: close" in head
    reply = json.loads(body)
    assert reply == {"status": "healthy", "query": "", "headers": []}  # no client headers reach the API app
    assert app.state.health_calls == 1


async def test_engine_unhealthy_is_reflected(kh):
    app = _api_app(health_status=503)
    async with _listening(kh, app) as (port, _):
        data = await _exchange(port, _get("/health"))
    assert data.startswith(b"HTTP/1.1 503")
    assert b'"unhealthy"' in data


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/health"),
        ("HEAD", "/health"),
        ("PUT", "/health"),
        ("GET", "/health/"),
        ("GET", "//health"),
        ("GET", "/health?verbose=1"),
        ("GET", "/healthz"),
        ("GET", "/v1/models"),
        ("GET", "/kubetee/evidence"),
        ("POST", "/v1/images/generations"),
        ("GET", "/"),
        ("GET", "http://localhost/health"),
    ],
)
async def test_everything_else_is_404(kh, method, path):
    app = _api_app()
    async with _listening(kh, app) as (port, _):
        data = await _exchange(port, _get(path, method))
    assert data.startswith(b"HTTP/1.1 404"), data[:40]
    assert app.state.health_calls == 0


@pytest.mark.parametrize(
    "request_bytes",
    [b"GET /health\r\n\r\n", b"GET /health HTTP/2.0\r\n\r\n", b"\r\n\r\n", b"GET  /health HTTP/1.1\r\n\r\n"],
)
async def test_malformed_request_line_is_400(kh, request_bytes):
    app = _api_app()
    async with _listening(kh, app) as (port, _):
        data = await _exchange(port, request_bytes)
    assert data.startswith(b"HTTP/1.1 400"), data[:40]
    assert app.state.health_calls == 0


async def test_websocket_upgrade_is_not_forwarded(kh):
    app = _api_app()
    async with _listening(kh, app) as (port, _):
        data = await _exchange(
            port,
            _get("/v1/realtime", extra="Upgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: x\r\n"),
        )
    assert data.startswith(b"HTTP/1.1 404")


@pytest.mark.parametrize(
    "server",
    [
        None,
        SimpleNamespace(started=False, should_exit=False),
        SimpleNamespace(started=True, should_exit=True),
    ],
)
async def test_api_server_not_serving_is_503(kh, server):
    app = _api_app()
    app.state.server = server
    status, body = await kh.api_health(app)
    assert status == 503
    assert b"not serving" in body
    assert app.state.health_calls == 0


async def test_api_health_that_hangs_or_fails_is_503(kh, monkeypatch):
    monkeypatch.setattr(kh, "API_HEALTH_TIMEOUT_S", 0.2)
    hang = FastAPI()
    hang.state.server = SimpleNamespace(started=True, should_exit=False)

    @hang.get("/health")
    async def hang_health() -> None:
        await asyncio.Event().wait()

    started = asyncio.get_running_loop().time()
    assert (await kh.api_health(hang))[0] == 503
    assert asyncio.get_running_loop().time() - started < 2

    async def broken(scope, receive, send):
        raise RuntimeError("boom")

    broken.state = SimpleNamespace(server=SimpleNamespace(started=True, should_exit=False))
    assert (await kh.api_health(broken))[0] == 503


async def test_idle_connections_are_dropped_and_the_cap_closes_at_accept(kh, monkeypatch):
    monkeypatch.setattr(kh, "REQUEST_DEADLINE_S", 0.5)
    monkeypatch.setattr(kh, "MAX_CONNECTIONS", 4)
    app = _api_app()
    async with _listening(kh, app) as (port, server):
        idle = [await asyncio.open_connection("127.0.0.1", port) for _ in range(4)]
        await _wait_until(lambda: server.open_connections == 4)

        # Over the cap: closed at accept, no answer, even for a valid request.
        assert await _exchange(port, _get("/health"), timeout=2) == b""
        assert server.rejected >= 1

        # The idle connections are dropped at the deadline, without an answer.
        for reader, _ in idle:
            assert await asyncio.wait_for(reader.read(), 3) == b""
        await _wait_until(lambda: server.open_connections == 0)
        assert server.timed_out == 4
        for _, writer in idle:
            writer.close()

        # And the listener answers again.
        assert (await _exchange(port, _get("/health"))).startswith(b"HTTP/1.1 200")


async def test_header_trickle_is_dropped_at_the_deadline(kh, monkeypatch):
    monkeypatch.setattr(kh, "REQUEST_DEADLINE_S", 0.5)
    app = _api_app()
    async with _listening(kh, app) as (port, server):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        received = b""
        started = asyncio.get_running_loop().time()
        try:
            for byte in _get("/health"):
                writer.write(bytes([byte]))
                await writer.drain()
                await asyncio.sleep(0.05)
        except ConnectionError:
            pass
        with contextlib.suppress(ConnectionError):
            received = await asyncio.wait_for(reader.read(), 3)
        writer.close()
        assert received == b""
        assert asyncio.get_running_loop().time() - started < 3
        assert server.timed_out == 1
        assert app.state.health_calls == 0


async def test_oversized_headers_are_dropped(kh):
    app = _api_app()
    async with _listening(kh, app) as (port, _):
        data = await _exchange(port, _get("/health", extra="X-Pad: " + "a" * (2 * kh.MAX_HEADER_BYTES) + "\r\n"))
    assert data == b""
    assert app.state.health_calls == 0


async def test_listener_failure_stops_the_api_server(kh, monkeypatch):
    app = _api_app()
    api = app.state.server

    async def broken_serve_forever(self):
        raise RuntimeError("listener died")

    monkeypatch.setattr(kh.HealthOnlyServer, "serve_forever", broken_serve_forever)
    sock = kh.bind_health_socket("127.0.0.1", 0)
    server = kh.HealthOnlyServer(app, sock)
    try:
        await kh._serve(server, app, 1, asyncio.Event())
    finally:
        await server.close()
        sock.close()
    assert api.should_exit is True


async def test_listener_is_noop_without_port(kh):
    app = _api_app()
    async with kh.health_only_listener(app, _args(health_only_port=None)) as server:
        assert server is None


async def test_port_conflict_fails_before_serving(kh):
    app = _api_app()
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        port = busy.getsockname()[1]
        with pytest.raises(OSError):
            async with kh.health_only_listener(app, _args(health_only_port=port)):
                pass


# --------------------------------------------------- end to end, real sockets


def _write_pki(tmp: Path) -> dict[str, Path]:
    """A CA, a serving leaf with loopback SANs and a client leaf."""
    now = datetime.datetime.now(datetime.timezone.utc)

    def name(cn: str) -> x509.Name:
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])

    def leaf(cn: str, ca_key, ca_name, eku, sans=None):
        key = ec.generate_private_key(ec.SECP256R1())
        builder = (
            x509.CertificateBuilder()
            .subject_name(name(cn))
            .issuer_name(ca_name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=1))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.ExtendedKeyUsage(eku), critical=False)
        )
        if sans:
            builder = builder.add_extension(x509.SubjectAlternativeName(sans), critical=False)
        return key, builder.sign(ca_key, hashes.SHA256())

    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(name("test-ca"))
        .issuer_name(name("test-ca"))
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    import ipaddress

    server_key, server_cert = leaf(
        "vllm-omni-backend",
        ca_key,
        ca_cert.subject,
        [ExtendedKeyUsageOID.SERVER_AUTH, ExtendedKeyUsageOID.CLIENT_AUTH],
        [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))],
    )
    client_key, client_cert = leaf("gateway", ca_key, ca_cert.subject, [ExtendedKeyUsageOID.CLIENT_AUTH])

    def pem_key(key) -> bytes:
        return key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )

    paths = {
        "ca": tmp / "ca.pem",
        "cert": tmp / "tls.crt",
        "key": tmp / "tls.key",
        "client_cert": tmp / "client.crt",
        "client_key": tmp / "client.key",
    }
    paths["ca"].write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    paths["cert"].write_bytes(server_cert.public_bytes(serialization.Encoding.PEM))
    paths["key"].write_bytes(pem_key(server_key))
    paths["client_cert"].write_bytes(client_cert.public_bytes(serialization.Encoding.PEM))
    paths["client_key"].write_bytes(pem_key(client_key))
    return paths


class _QuietServer(uvicorn.Server):
    """vLLM's NoSignalServer leaves signals alone; so does this stand-in."""

    @contextlib.contextmanager
    def capture_signals(self):
        yield


def _tls_request(port: int, request: bytes, ctx: ssl.SSLContext | None) -> bytes:
    """Send one request; return the bytes received (b"" if the peer closed)."""
    with socket.create_connection(("127.0.0.1", port), timeout=5) as raw:
        if ctx is None:
            raw.sendall(request)
            data = b""
            while chunk := raw.recv(65536):
                data += chunk
            return data
        with ctx.wrap_socket(raw, server_hostname="localhost") as tls:
            tls.sendall(request)
            data = b""
            while chunk := tls.recv(65536):
                data += chunk
            return data


def _client_ctx(pki, with_cert: bool, max_tls12: bool = False) -> ssl.SSLContext:
    ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(pki["ca"]))
    if with_cert:
        ctx.load_cert_chain(str(pki["client_cert"]), str(pki["client_key"]))
    if max_tls12:
        ctx.maximum_version = ssl.TLSVersion.TLSv1_2
    return ctx


def _no_http_response(port: int, ctx: ssl.SSLContext | None) -> bool:
    """True when the request got no HTTP response (TLS failure or close)."""
    try:
        data = _tls_request(port, _get("/health"), ctx)
    except (ssl.SSLError, ConnectionError, OSError):
        return True
    return not data.startswith(b"HTTP/")


def _refused(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return False
    except OSError:
        return True


def _open_idle_tls(port: int, ctx: ssl.SSLContext, count: int) -> list[ssl.SSLSocket]:
    """Complete ``count`` mTLS handshakes and send nothing."""
    conns = []
    for _ in range(count):
        raw = socket.create_connection(("127.0.0.1", port), timeout=5)
        conns.append(ctx.wrap_socket(raw, server_hostname="localhost"))
    return conns


async def test_mtls_api_port_and_health_only_port_end_to_end(kh, tmp_path, monkeypatch):
    monkeypatch.setattr(kh, "REQUEST_DEADLINE_S", 1.5)
    monkeypatch.setattr(kh, "MAX_CONNECTIONS", 4)
    pki = _write_pki(tmp_path)
    api_port, health_port = _free_port(), _free_port()
    app = _api_app()
    app.state.server = None
    args = _args(
        health_only_port=health_port, port=api_port, ssl_certfile=str(pki["cert"]), ssl_ca_certs=str(pki["ca"])
    )

    # The API listener as vLLM's serve_http builds it: uvicorn.Config with the
    # CLI TLS arguments (--ssl-cert-reqs 2 = ssl.CERT_REQUIRED) and the
    # KubeTEE TLS 1.3 minimum. A small concurrency limit stands in for a
    # saturated API listener.
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=api_port,
        log_config=None,
        log_level="warning",
        lifespan="off",
        limit_concurrency=3,
        ssl_keyfile=str(pki["key"]),
        ssl_certfile=str(pki["cert"]),
        ssl_ca_certs=str(pki["ca"]),
        ssl_cert_reqs=int(ssl.CERT_REQUIRED),
        **kh.mtls_uvicorn_kwargs(args),
    )
    config.load()
    assert config.ssl.minimum_version == ssl.TLSVersion.TLSv1_3
    api_server = _QuietServer(config)
    app.state.server = api_server

    async with kh.health_only_listener(app, args) as health_server:
        assert health_server is not None
        # Bound but not accepting until the API server has started.
        assert await asyncio.to_thread(_refused, health_port)

        api_task = asyncio.create_task(api_server.serve())
        await _wait_until(lambda: api_server.started and health_server.started)

        # 1. API port: TLS 1.2 is refused, even with a valid client certificate.
        with pytest.raises((ssl.SSLError, ConnectionError)):
            await asyncio.to_thread(_tls_request, api_port, _get("/health"), _client_ctx(pki, True, True))
        #    No client certificate -> no HTTP response (TLS 1.3 alert on first read).
        assert await asyncio.to_thread(_no_http_response, api_port, _client_ctx(pki, False))
        #    Plain HTTP to the TLS port gets no HTTP response either.
        assert await asyncio.to_thread(_no_http_response, api_port, None)

        # 2. API port with a CA-issued client certificate over TLS 1.3 works.
        data = await asyncio.to_thread(_tls_request, api_port, _get("/health"), _client_ctx(pki, True))
        assert data.startswith(b"HTTP/1.1 200")

        # 3. Health-only port: plain HTTP, GET /health only; TLS clients get nothing.
        assert (await _exchange(health_port, _get("/health"))).startswith(b"HTTP/1.1 200")
        assert (await _exchange(health_port, _get("/v1/models"))).startswith(b"HTTP/1.1 404")
        assert await asyncio.to_thread(_no_http_response, health_port, _client_ctx(pki, True))

        # 4. API listener saturated (idle authenticated connections at its
        #    limit): the API answers 503, the health port still answers 200.
        held = await asyncio.to_thread(_open_idle_tls, api_port, _client_ctx(pki, True), 3)
        try:
            data = await asyncio.to_thread(_tls_request, api_port, _get("/health"), _client_ctx(pki, True))
            assert data.startswith(b"HTTP/1.1 503")
            assert (await _exchange(health_port, _get("/health"))).startswith(b"HTTP/1.1 200")
        finally:
            for conn in held:
                conn.close()

        # 5. Health listener saturated (idle connections at its cap): the next
        #    health connection is closed at accept; the API port still answers.
        await asyncio.sleep(0.2)  # let the API listener see those closes
        idle = [await asyncio.open_connection("127.0.0.1", health_port) for _ in range(4)]
        await _wait_until(lambda: health_server.open_connections == 4)
        assert await _exchange(health_port, _get("/health"), timeout=2) == b""
        data = await asyncio.to_thread(_tls_request, api_port, _get("/health"), _client_ctx(pki, True))
        assert data.startswith(b"HTTP/1.1 200")
        await _wait_until(lambda: health_server.open_connections == 0, timeout=5)
        for _, writer in idle:
            writer.close()
        assert (await _exchange(health_port, _get("/health"))).startswith(b"HTTP/1.1 200")

        # 6. API server draining -> the health port reports 503.
        api_server.should_exit = True
        assert (await _exchange(health_port, _get("/health"))).startswith(b"HTTP/1.1 503")
        await asyncio.wait_for(api_task, 10)

    # 7. The listener is gone with the API server.
    assert await asyncio.to_thread(_refused, health_port)
