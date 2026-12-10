# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Plain-HTTP health-only listener for certificate-free Kubelet probes.

With ``--ssl-cert-reqs 2`` every request to the API port must present a
client certificate, which Kubelet ``httpGet`` probes cannot do, and exec
probes are not an option when the guest policy denies process execution.
``--health-only-port`` opens a second listener, in plain HTTP, that answers
exactly one request: ``GET /health``. It is not a mount of the API app: every
other method, path or protocol gets 404 (WebSocket upgrades included), and
the one allowed request is forwarded to the API app's own ``/health`` handler
with a fixed scope (no query string, no client headers), so the answer is the
API server's answer (200 healthy, 503 engine dead).

Lifecycle: the socket is bound before the API server starts, so a port
conflict fails startup. The listener begins accepting only once the API
server has started, stops when it stops, and stops the API server if it
exits on its own, so a probe never sees a listener whose server is gone.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
import ssl
from collections.abc import AsyncIterator, Generator
from typing import Any

import uvicorn

# Stdlib logger: this module stays importable without vLLM (unit tests load it by path).
logger = logging.getLogger(__name__)

HEALTH_PATH = "/health"
_READY_POLL_S = 0.05
_STOP_TIMEOUT_S = 10.0
_NOT_FOUND = b'{"detail":"Not Found"}'
_NOT_SERVING = b'{"status":"unhealthy","reason":"API server is not serving"}'


def validate_health_only_args(args: Any) -> None:
    """Reject a ``--health-only-port`` that the API server cannot honour.

    The listener exists for one case: a strict-mTLS API port that probes
    cannot reach. It therefore requires a client-certificate-verifying TLS
    listener, a distinct TCP port, and a single API server process (several
    processes would each try to bind the port).
    """
    port = getattr(args, "health_only_port", None)
    if port is None:
        return
    if not 1 <= int(port) <= 65535:
        raise ValueError("--health-only-port must be between 1 and 65535")
    if getattr(args, "uds", None):
        raise ValueError("--health-only-port cannot be combined with --uds")
    if int(port) == int(getattr(args, "port", 0) or 0):
        raise ValueError("--health-only-port must differ from --port")
    cert_reqs = getattr(args, "ssl_cert_reqs", None)
    if (
        not getattr(args, "ssl_certfile", None)
        or not getattr(args, "ssl_keyfile", None)
        or not getattr(args, "ssl_ca_certs", None)
        or cert_reqs is None
        or int(cert_reqs) != int(ssl.CERT_REQUIRED)
    ):
        raise ValueError(
            "--health-only-port requires client certificate verification on the API port: "
            "--ssl-certfile, --ssl-keyfile, --ssl-ca-certs and --ssl-cert-reqs 2"
        )
    if getattr(args, "headless", False):
        raise ValueError("--health-only-port cannot be used with --headless (no API server)")
    if (getattr(args, "api_server_count", None) or 1) > 1:
        raise ValueError("--health-only-port requires a single API server (--api-server-count 1)")


async def _send_json(send: Any, status: int, body: bytes) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


def _api_server(app: Any) -> Any:
    state = getattr(app, "state", None)
    return getattr(state, "server", None) if state is not None else None


def _api_serving(app: Any) -> bool:
    api = _api_server(app)
    return api is not None and bool(getattr(api, "started", False)) and not getattr(api, "should_exit", False)


class HealthOnlyApp:
    """ASGI app that forwards ``GET /health`` to the API app, 404 otherwise."""

    def __init__(self, api_app: Any) -> None:
        self._api_app = api_app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            # The listener runs with ws="none" and lifespan="off"; refuse any
            # other scope type rather than hand it to the API app.
            return
        if scope.get("method") != "GET" or scope.get("path") != HEALTH_PATH:
            await _send_json(send, 404, _NOT_FOUND)
            return
        if not _api_serving(self._api_app):
            # The API listener is down or draining: unhealthy, whatever the engine says.
            await _send_json(send, 503, _NOT_SERVING)
            return
        host = [(k, v) for k, v in scope.get("headers", []) if k == b"host"]
        forwarded = {
            "type": "http",
            "asgi": scope.get("asgi", {"version": "3.0"}),
            "http_version": scope.get("http_version", "1.1"),
            "scheme": scope.get("scheme", "http"),
            "server": scope.get("server"),
            "client": scope.get("client"),
            "method": "GET",
            "root_path": "",
            "path": HEALTH_PATH,
            "raw_path": HEALTH_PATH.encode("ascii"),
            "query_string": b"",
            "headers": host,
            "state": {},
        }
        await self._api_app(forwarded, receive, send)


class _NoSignalServer(uvicorn.Server):
    """The API server owns SIGINT/SIGTERM; this listener must not take them."""

    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None, None, None]:
        yield

    def install_signal_handlers(self) -> None:  # uvicorn < 0.29
        return


def bind_health_socket(host: str | None, port: int) -> socket.socket:
    """Bind the listener's TCP socket now, so a conflict fails startup."""
    bind_host = host or "0.0.0.0"
    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((bind_host, port))
    except BaseException:
        sock.close()
        raise
    return sock


async def _serve(server: _NoSignalServer, sock: socket.socket, app: Any, port: int) -> None:
    # serve_http stores the API server on app.state.server; wait until it has
    # started, so the health port never answers before the API port does.
    while True:
        api = _api_server(app)
        if server.should_exit:
            return
        if api is not None and getattr(api, "started", False):
            break
        await asyncio.sleep(_READY_POLL_S)
    try:
        await server.serve(sockets=[sock])
    except Exception:
        logger.exception("Health-only listener on port %d failed", port)
    finally:
        if not server.should_exit:
            logger.error("Health-only listener on port %d exited; stopping the API server", port)
            api = _api_server(app)
            if api is not None:
                api.should_exit = True


@contextlib.asynccontextmanager
async def health_only_listener(app: Any, args: Any) -> AsyncIterator[uvicorn.Server | None]:
    """Run the health-only listener for the lifetime of the API server.

    A no-op when ``--health-only-port`` is not set.
    """
    port = getattr(args, "health_only_port", None)
    if port is None:
        yield None
        return
    validate_health_only_args(args)
    sock = bind_health_socket(getattr(args, "host", None), int(port))
    config = uvicorn.Config(
        HealthOnlyApp(app),
        lifespan="off",
        ws="none",
        log_config=None,
        log_level="warning",
        access_log=False,
        proxy_headers=False,
        server_header=False,
        date_header=False,
        timeout_keep_alive=5,
        limit_concurrency=64,
    )
    server = _NoSignalServer(config)
    task = asyncio.create_task(_serve(server, sock, app, int(port)), name="kubetee-health-only")
    logger.info(
        "Health-only listener: plain HTTP GET %s on %s:%d; the API port requires client certificates",
        HEALTH_PATH,
        getattr(args, "host", None) or "0.0.0.0",
        int(port),
    )
    try:
        yield server
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(asyncio.shield(task), _STOP_TIMEOUT_S)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            task.cancel()
        finally:
            sock.close()
