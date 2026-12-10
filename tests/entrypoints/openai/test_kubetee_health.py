# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""L1 tests for the KubeTEE health-only listener (``--health-only-port``).

The module is loaded by file path so the tests need only uvicorn, FastAPI,
httpx and cryptography, not vLLM or torch. The end-to-end case runs a real
Uvicorn mTLS listener with the TLS keyword arguments vLLM's ``serve_http``
forwards (``ssl_keyfile``, ``ssl_certfile``, ``ssl_ca_certs``,
``ssl_cert_reqs``) next to the health-only listener, on loopback sockets.
"""

from __future__ import annotations

import asyncio
import datetime
import importlib.util
import socket
import ssl
from pathlib import Path
from types import SimpleNamespace

import httpx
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


# --------------------------------------------------------------- ASGI routing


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


async def _client(kh, app: FastAPI) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=kh.HealthOnlyApp(app))
    return httpx.AsyncClient(transport=transport, base_url="http://probe")


async def test_get_health_is_forwarded_with_a_fixed_scope(kh):
    app = _api_app()
    async with await _client(kh, app) as client:
        response = await client.get(
            "/health?verbose=1",
            headers={"Authorization": "Bearer x", "X-Forwarded-For": "10.0.0.1", "Origin": "https://evil"},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["query"] == ""  # query string dropped
    assert body["headers"] == ["host"]  # client headers dropped
    assert app.state.health_calls == 1


async def test_engine_unhealthy_is_reflected(kh):
    app = _api_app(health_status=503)
    async with await _client(kh, app) as client:
        response = await client.get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "unhealthy"


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/health"),
        ("HEAD", "/health"),
        ("PUT", "/health"),
        ("GET", "/health/"),
        ("GET", "//health"),
        ("GET", "/healthz"),
        ("GET", "/v1/models"),
        ("GET", "/kubetee/evidence"),
        ("POST", "/v1/images/generations"),
        ("GET", "/"),
    ],
)
async def test_everything_else_is_404(kh, method, path):
    app = _api_app()
    async with await _client(kh, app) as client:
        response = await client.request(method, path)
    assert response.status_code == 404
    assert app.state.health_calls == 0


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
    async with await _client(kh, app) as client:
        response = await client.get("/health")
    assert response.status_code == 503
    assert app.state.health_calls == 0


async def test_non_http_scope_is_not_forwarded(kh):
    app = _api_app()
    sent = []

    async def send(message):
        sent.append(message)

    await kh.HealthOnlyApp(app)({"type": "websocket", "path": "/health"}, None, send)
    assert sent == []
    assert app.state.health_calls == 0


async def test_listener_exit_stops_the_api_server(kh, monkeypatch):
    app = _api_app()
    api = app.state.server

    async def broken_serve(self, sockets=None):
        raise RuntimeError("listener died")

    monkeypatch.setattr(kh._NoSignalServer, "serve", broken_serve)
    server = kh._NoSignalServer(uvicorn.Config(kh.HealthOnlyApp(app), lifespan="off", log_config=None))
    with socket.socket() as sock:
        await kh._serve(server, sock, app, 1)
    assert api.should_exit is True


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


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _raw_request(port: int, request: bytes, ctx: ssl.SSLContext | None = None) -> bytes:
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


def _get(path: str, method: str = "GET") -> bytes:
    return f"{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n".encode()


def _client_ctx(pki, with_cert: bool, max_tls12: bool = False) -> ssl.SSLContext:
    ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(pki["ca"]))
    if with_cert:
        ctx.load_cert_chain(str(pki["client_cert"]), str(pki["client_key"]))
    if max_tls12:
        ctx.maximum_version = ssl.TLSVersion.TLSv1_2
    return ctx


def _no_http_response(port: int, ctx: ssl.SSLContext) -> bool:
    """True when the request got no HTTP response (TLS failure or close)."""
    try:
        data = _raw_request(port, _get("/health"), ctx)
    except (ssl.SSLError, ConnectionError, OSError):
        return True
    return not data.startswith(b"HTTP/")


async def _wait_until(predicate, timeout: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.05)


def _refused(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return False
    except OSError:
        return True


async def test_mtls_api_port_and_health_only_port_end_to_end(kh, tmp_path):
    pki = _write_pki(tmp_path)
    api_port, health_port = _free_port(), _free_port()
    app = _api_app()
    app.state.server = None

    # The API listener as vLLM's serve_http builds it: uvicorn.Config with the
    # CLI TLS arguments, --ssl-cert-reqs 2 = ssl.CERT_REQUIRED.
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=api_port,
        log_config=None,
        log_level="warning",
        lifespan="off",
        ssl_keyfile=str(pki["key"]),
        ssl_certfile=str(pki["cert"]),
        ssl_ca_certs=str(pki["ca"]),
        ssl_cert_reqs=int(ssl.CERT_REQUIRED),
    )
    config.load()
    # vLLM's NoSignalServer leaves signals alone too; so does this stand-in.
    api_server = kh._NoSignalServer(config)
    app.state.server = api_server

    args = _args(health_only_port=health_port, port=api_port, ssl_certfile=str(pki["cert"]))
    async with kh.health_only_listener(app, args) as health_server:
        assert health_server is not None
        # Bound but not accepting until the API server has started.
        assert await asyncio.to_thread(_refused, health_port)

        api_task = asyncio.create_task(api_server.serve())
        await _wait_until(lambda: api_server.started and health_server.started)

        # 1. API port: no client certificate -> the TLS handshake fails.
        #    TLS 1.2: the server rejects during the handshake itself.
        with pytest.raises((ssl.SSLError, ConnectionError)):
            await asyncio.to_thread(_raw_request, api_port, _get("/health"), _client_ctx(pki, False, True))
        #    TLS 1.3: the client's handshake ends first; the server's
        #    certificate_required alert arrives on the first read. No HTTP.
        assert await asyncio.to_thread(_no_http_response, api_port, _client_ctx(pki, False))
        #    Plain HTTP to the TLS port gets no HTTP response either.
        assert await asyncio.to_thread(_no_http_response, api_port, None)

        # 2. API port with a CA-issued client certificate works.
        data = await asyncio.to_thread(_raw_request, api_port, _get("/health"), _client_ctx(pki, True))
        assert data.startswith(b"HTTP/1.1 200")
        data = await asyncio.to_thread(_raw_request, api_port, _get("/v1/models"), _client_ctx(pki, True))
        assert data.startswith(b"HTTP/1.1 200")

        # 3. Health-only port: plain HTTP, GET /health only.
        data = await asyncio.to_thread(_raw_request, health_port, _get("/health"))
        assert data.startswith(b"HTTP/1.1 200")
        assert b'"healthy"' in data
        for method, path in (("GET", "/v1/models"), ("GET", "/kubetee/evidence"), ("POST", "/health")):
            data = await asyncio.to_thread(_raw_request, health_port, _get(path, method))
            assert data.startswith(b"HTTP/1.1 404"), (method, path, data[:40])
        # A TLS client gets nothing from the plain listener.
        assert await asyncio.to_thread(_no_http_response, health_port, _client_ctx(pki, True))

        # 4. API server draining -> the health port reports 503.
        api_server.should_exit = True
        data = await asyncio.to_thread(_raw_request, health_port, _get("/health"))
        assert data.startswith(b"HTTP/1.1 503")
        await asyncio.wait_for(api_task, 10)

    # 5. The listener is gone with the API server.
    assert await asyncio.to_thread(_refused, health_port)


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
