# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""KubeTEE strict-mTLS serving: TLS 1.3 minimum and a health-only listener.

With ``--ssl-cert-reqs 2`` every request to the API port must present a
client certificate, which Kubelet ``httpGet`` probes cannot do.
``--health-only-port`` opens a second listener, in plain HTTP, that answers
exactly one request: ``GET /health``. It is not a mount of the API app: any
other method, path or protocol gets 404 (or 400 when the request line is not
HTTP/1.x), and the one allowed request is passed to the API app's own
``/health`` handler with a fixed scope (no query string, no client headers),
so the answer is the API server's answer (200 healthy, 503 engine dead).

The listener is a small asyncio server rather than a second Uvicorn, so that
an idle or slow client cannot hold it:

* at most ``MAX_CONNECTIONS`` connections are open at once, separately from
  the API listener; a connection over the cap is closed as soon as it is
  accepted;
* the request line and headers (at most ``MAX_HEADER_BYTES``) must arrive
  within ``REQUEST_DEADLINE_S`` of accept, or the connection is dropped
  without an answer; this also ends a client that trickles its headers;
* one request per connection (``Connection: close``); the API health call
  and the response write each have their own timeout.

Lifecycle: the socket is bound before the API server starts, so a port
conflict fails startup. The listener begins accepting only once the API
server has started, stops when it stops, and stops the API server if it
fails on its own, so a probe never sees a listener whose server is gone.

``mtls_uvicorn_kwargs`` makes the strict-mTLS API listener refuse TLS
versions below 1.3 (Uvicorn's ``ssl_context_factory``).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
import ssl
from collections.abc import AsyncIterator, Callable
from typing import Any

# Stdlib logger: this module stays importable without vLLM (unit tests load it by path).
logger = logging.getLogger(__name__)

HEALTH_PATH = "/health"
MAX_CONNECTIONS = 16
REQUEST_DEADLINE_S = 2.0
MAX_HEADER_BYTES = 8192
API_HEALTH_TIMEOUT_S = 5.0
WRITE_TIMEOUT_S = 2.0
_MAX_BODY_BYTES = 4096
_READY_POLL_S = 0.05
_STOP_TIMEOUT_S = 10.0
_BACKLOG = 32
_REASONS = {200: "OK", 400: "Bad Request", 404: "Not Found", 500: "Internal Server Error", 503: "Service Unavailable"}
_NOT_FOUND = b'{"detail":"Not Found"}'
_BAD_REQUEST = b'{"detail":"Bad Request"}'
_NOT_SERVING = b'{"status":"unhealthy","reason":"API server is not serving"}'
_NO_ANSWER = b'{"status":"unhealthy","reason":"health check did not answer"}'


def _strict_mtls(args: Any) -> bool:
    cert_reqs = getattr(args, "ssl_cert_reqs", None)
    return (
        bool(getattr(args, "ssl_certfile", None))
        and bool(getattr(args, "ssl_ca_certs", None))
        and cert_reqs is not None
        and int(cert_reqs) == int(ssl.CERT_REQUIRED)
    )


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
    if not getattr(args, "ssl_keyfile", None) or not _strict_mtls(args):
        raise ValueError(
            "--health-only-port requires client certificate verification on the API port: "
            "--ssl-certfile, --ssl-keyfile, --ssl-ca-certs and --ssl-cert-reqs 2"
        )
    if getattr(args, "headless", False):
        raise ValueError("--health-only-port cannot be used with --headless (no API server)")
    if (getattr(args, "api_server_count", None) or 1) > 1:
        raise ValueError("--health-only-port requires a single API server (--api-server-count 1)")


# ------------------------------------------------------------ TLS 1.3 minimum


def tls13_context_factory(config: Any, default_factory: Callable[[], ssl.SSLContext]) -> ssl.SSLContext:
    """Uvicorn ``ssl_context_factory``: the default context, TLS 1.3 minimum."""
    context = default_factory()
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    return context


def mtls_uvicorn_kwargs(args: Any) -> dict[str, Any]:
    """Extra Uvicorn arguments for the API listener in strict-mTLS mode.

    Needs Uvicorn >= 0.47 (``ssl_context_factory``); an older Uvicorn rejects
    the argument and the server does not start, rather than accept TLS 1.2.
    """
    if not _strict_mtls(args):
        return {}
    return {"ssl_context_factory": tls13_context_factory}


# ---------------------------------------------------------- health listener


def _api_server(app: Any) -> Any:
    state = getattr(app, "state", None)
    return getattr(state, "server", None) if state is not None else None


def _api_serving(app: Any) -> bool:
    api = _api_server(app)
    return api is not None and bool(getattr(api, "started", False)) and not getattr(api, "should_exit", False)


async def api_health(app: Any) -> tuple[int, bytes]:
    """Call the API app's ``/health`` with a fixed scope; (status, body)."""
    if not _api_serving(app):
        # The API listener is down or draining: unhealthy, whatever the engine says.
        return 503, _NOT_SERVING
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "scheme": "http",
        "server": None,
        "client": None,
        "method": "GET",
        "root_path": "",
        "path": HEALTH_PATH,
        "raw_path": HEALTH_PATH.encode("ascii"),
        "query_string": b"",
        "headers": [],
        "state": {},
    }
    request_sent = False
    status: int | None = None
    body = bytearray()

    async def receive() -> dict[str, Any]:
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await asyncio.Event().wait()  # no disconnect until the call ends
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            status = int(message["status"])
        elif message["type"] == "http.response.body" and len(body) < _MAX_BODY_BYTES:
            body.extend(message.get("body", b"")[: _MAX_BODY_BYTES - len(body)])

    try:
        await asyncio.wait_for(app(scope, receive, send), API_HEALTH_TIMEOUT_S)
    except asyncio.TimeoutError:
        return 503, _NO_ANSWER
    except Exception:
        logger.exception("Health-only listener: the API health handler failed")
        return 503, _NO_ANSWER
    if status is None:
        return 503, _NO_ANSWER
    return status, bytes(body)


def _response(status: int, body: bytes) -> bytes:
    head = (
        f"HTTP/1.1 {status} {_REASONS.get(status, 'Status')}\r\n"
        "content-type: application/json\r\n"
        f"content-length: {len(body)}\r\n"
        "connection: close\r\n\r\n"
    )
    return head.encode("ascii") + body


async def _answer(app: Any, head: bytes) -> tuple[int, bytes]:
    request_line = head.split(b"\r\n", 1)[0]
    parts = request_line.split(b" ")
    if len(parts) != 3 or parts[2] not in (b"HTTP/1.0", b"HTTP/1.1"):
        return 400, _BAD_REQUEST
    method, target, _ = parts
    if method != b"GET" or target != HEALTH_PATH.encode("ascii"):
        return 404, _NOT_FOUND
    return await api_health(app)


class HealthOnlyServer:
    """Plain-HTTP ``GET /health`` server with a connection cap and deadlines."""

    def __init__(self, app: Any, sock: socket.socket) -> None:
        self._app = app
        self._sock = sock
        self._max_connections = MAX_CONNECTIONS
        self._request_deadline_s = REQUEST_DEADLINE_S
        self._server: asyncio.Server | None = None
        self._open: set[asyncio.StreamWriter] = set()
        self._closing = False
        self.started = False
        self.rejected = 0
        self.timed_out = 0

    @property
    def open_connections(self) -> int:
        return len(self._open)

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._handle, sock=self._sock, limit=MAX_HEADER_BYTES, backlog=_BACKLOG
        )
        self.started = True

    async def serve_forever(self) -> None:
        assert self._server is not None
        await self._server.serve_forever()

    async def close(self) -> None:
        self._closing = True
        if self._server is not None:
            self._server.close()
        for writer in list(self._open):
            writer.transport.abort()
        if self._server is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._server.wait_closed(), _STOP_TIMEOUT_S)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._closing or len(self._open) >= self._max_connections:
            self.rejected += 1
            writer.transport.abort()  # over the cap: closed at accept
            return
        self._open.add(writer)
        try:
            try:
                head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), self._request_deadline_s)
            except asyncio.TimeoutError:
                self.timed_out += 1
                writer.transport.abort()  # no complete request in time: no answer
                return
            except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ValueError, ConnectionError):
                writer.transport.abort()
                return
            status, body = await _answer(self._app, head)
            writer.write(_response(status, body))
            await asyncio.wait_for(writer.drain(), WRITE_TIMEOUT_S)
            writer.close()
        except (asyncio.TimeoutError, ConnectionError):
            writer.transport.abort()
        except Exception:
            logger.exception("Health-only listener: request failed")
            writer.transport.abort()
        finally:
            self._open.discard(writer)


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


async def _serve(server: HealthOnlyServer, app: Any, port: int, stop: asyncio.Event) -> None:
    # serve_http stores the API server on app.state.server; wait until it has
    # started, so the health port never answers before the API port does.
    while True:
        if stop.is_set():
            return
        api = _api_server(app)
        if api is not None and getattr(api, "started", False):
            break
        await asyncio.sleep(_READY_POLL_S)
    try:
        await server.start()
        await server.serve_forever()
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Health-only listener on port %d failed", port)
    if not stop.is_set():
        logger.error("Health-only listener on port %d exited; stopping the API server", port)
        api = _api_server(app)
        if api is not None:
            api.should_exit = True


@contextlib.asynccontextmanager
async def health_only_listener(app: Any, args: Any) -> AsyncIterator[HealthOnlyServer | None]:
    """Run the health-only listener for the lifetime of the API server.

    A no-op when ``--health-only-port`` is not set.
    """
    port = getattr(args, "health_only_port", None)
    if port is None:
        yield None
        return
    validate_health_only_args(args)
    sock = bind_health_socket(getattr(args, "host", None), int(port))
    server = HealthOnlyServer(app, sock)
    stop = asyncio.Event()
    task = asyncio.create_task(_serve(server, app, int(port), stop), name="kubetee-health-only")
    logger.info(
        "Health-only listener: plain HTTP GET %s on %s:%d (at most %d connections, %.1f s request deadline)",
        HEALTH_PATH,
        getattr(args, "host", None) or "0.0.0.0",
        int(port),
        MAX_CONNECTIONS,
        REQUEST_DEADLINE_S,
    )
    try:
        yield server
    finally:
        stop.set()
        await server.close()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await asyncio.wait_for(task, _STOP_TIMEOUT_S)
        sock.close()
