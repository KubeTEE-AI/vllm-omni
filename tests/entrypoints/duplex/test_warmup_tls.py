# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The single-frontend duplex warmup skips at once when the API port serves TLS."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from vllm_omni.entrypoints.duplex import warmup

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


async def test_warmup_skips_at_once_on_a_tls_api_port(monkeypatch):
    def _no_http(*_args, **_kwargs):
        raise AssertionError("the warmup must not self-connect to a TLS port")

    monkeypatch.setattr(warmup.httpx, "AsyncClient", _no_http)
    monkeypatch.setattr(
        warmup, "lookup_duplex_plugin", lambda *_a: (_ for _ in ()).throw(AssertionError("engine not consulted"))
    )
    done = asyncio.Event()
    app = SimpleNamespace(state=SimpleNamespace(duplex_warmup_done=done, api_server_count=1, engine_client=object()))
    args = SimpleNamespace(api_server_count=1, port=8443, ssl_certfile="/certs/tls.crt", ssl_cert_reqs=2)

    warnings: list[str] = []
    monkeypatch.setattr(
        warmup, "logger", SimpleNamespace(warning=lambda msg, *a: warnings.append(msg % a if a else msg))
    )
    await asyncio.wait_for(warmup._warmup_duplex_realtime(app, args, 1), timeout=1)

    assert done.is_set()
    assert any("Duplex warmup skipped" in w for w in warnings)
