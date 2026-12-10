# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""L1 tests for the KubeTEE evidence relay (``GET /kubetee/evidence``).

Two parts:

* Conformance, ported from the SGLang backend's test: the constructions a
  client or the gateway verifies byte for byte (JCS, the epoch statement in
  REPORTDATA, the Layer-2 signature input, RFC 8032 Ed25519, the X.509 walk,
  InitData delivery). The known-answer vectors are the SGLang ones, so both
  backends produce identical bytes.
* Route behaviour with the attestation agent and NVML mocked: role scoping,
  nonce validation, fail-closed 503, the fresh CPU + GPU path, and
  registration only on a strict-mTLS listener.

The module is loaded by file path so neither vLLM nor torch is imported.
"""

from __future__ import annotations

import asyncio
import base64
import datetime
import gzip
import hashlib
import importlib.util
import ssl
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa
from cryptography.x509.oid import NameOID
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_MODULE_PATH = Path(__file__).resolve().parents[3] / "vllm_omni/entrypoints/openai/kubetee_evidence.py"


@pytest.fixture
def ke(monkeypatch):
    for name in (
        "KUBETEE_INITDATA_B64",
        "KUBETEE_INITDATA_PATH",
        "KUBETEE_EVIDENCE_MINT_FRESH",
        "KUBETEE_EVIDENCE_GPU_COUNT",
        "KUBETEE_EVIDENCE_ROLE",
        "KUBETEE_EVIDENCE_TEE_KEY",
        "KUBETEE_EVIDENCE_DOMAIN",
    ):
        monkeypatch.delenv(name, raising=False)
    spec = importlib.util.spec_from_file_location("kubetee_evidence_under_test", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # No measured InitData on a test host.
    module._INITDATA_TOML_PATH = "/nonexistent/initdata.toml"
    return module


def _self_signed(key, cn: str = "vllm-omni-backend") -> bytes:
    now = datetime.datetime.now(datetime.timezone.utc)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    algorithm = None if isinstance(key, ed25519.Ed25519PrivateKey) else hashes.SHA256()
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(days=2))
        .sign(key, algorithm)
    )
    return cert.public_bytes(serialization.Encoding.PEM)


@pytest.fixture
def cert_pem() -> bytes:
    return _self_signed(rsa.generate_private_key(public_exponent=65537, key_size=2048))


# ------------------------------------------------------------- conformance


def test_jcs_kats(ke):
    assert ke.jcs({"a": "b"}) == '{"a":"b"}'
    assert ke.jcs(()) == "[]"
    assert ke.jcs(("c", "b", "a")) == '["c","b","a"]'
    assert ke.jcs({"b": "2", "a": "1"}) == '{"a":"1","b":"2"}'
    assert ke.jcs({"a": "x\ny"}) == '{"a":"x\\ny"}'
    # Keys sort by UTF-16 code units (RFC 8785 section 3.2.3), not code points.
    assert ke.jcs({" ": "a", "\U0001d400": "b"}) == '{" ":"a","\U0001d400":"b"}'
    assert ke.jcs({"a": " ", " ": "\U0001d400"}) == '{"a":" "," ":"\U0001d400"}'
    for bad in (5, 5.5, True, None):
        with pytest.raises(TypeError):
            ke.jcs(bad)


def test_statement_and_report_data_kat(ke):
    keyset_digest = "sha256:" + "ab" * 32
    statement = ke.jcs(
        {
            "epoch_id": "1700000000000000000-1",
            "issued_at": "2026-11-24T12:00:00Z",
            "valid_until": "2026-11-24T12:05:00Z",
            "keyset_digest": keyset_digest,
            "purpose": ke.PURPOSE,
        }
    )
    assert statement == (
        '{"epoch_id":"1700000000000000000-1",'
        '"issued_at":"2026-11-24T12:00:00Z",'
        f'"keyset_digest":"{keyset_digest}",'
        f'"purpose":"{ke.PURPOSE}",'
        '"valid_until":"2026-11-24T12:05:00Z"}'
    )
    rd = ke.report_data(statement)
    assert rd.hex() == "7e779a9b03bee463a2ef333f4387d8bf364470b5b8964101f4e77da107a88e0d" + "00" * 32


def test_signature_input_kat(ke):
    sig_in = ke.signature_input(base64.b64encode(b"hello-quote").decode(), "ab" * 32, "1700000000000000000-1", 7)
    assert sig_in.hex() == (
        "ea00fd958854a303e798402c0c005cf8b136fc17dfab261f6142d02e71adc622"
        "9a2db2e23f1504cd056606553ac049c5e718e8f9ce9233876df1a7a1821af885"
        "313730303030303030303030303030303030302d31"
        "0000000000000007"
    )
    assert len(sig_in) == 93
    with pytest.raises(ValueError):
        ke.signature_input("x", "zz", "e", 0)


@pytest.mark.parametrize(
    ("seed_hex", "msg_hex", "pub_hex", "sig_hex"),
    [
        # RFC 8032 section 7.1, TEST 1 and TEST 2.
        (
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
            "",
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        ),
        (
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
            "72",
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        ),
    ],
)
def test_ed25519_rfc8032_vectors(ke, seed_hex, msg_hex, pub_hex, sig_hex):
    seed, msg, pub = bytes.fromhex(seed_hex), bytes.fromhex(msg_hex), bytes.fromhex(pub_hex)
    assert ke.ed25519_public_key(seed) == pub
    sig = ke.ed25519_sign(seed, msg)
    assert sig == bytes.fromhex(sig_hex)
    assert ke.ed25519_verify(pub, msg, sig)
    assert not ke.ed25519_verify(pub, b"x", sig)


def test_ed25519_matches_cryptography(ke):
    seed = bytes(range(32))
    ref = ed25519.Ed25519PrivateKey.from_private_bytes(seed)
    raw_pub = ref.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    assert ke.ed25519_public_key(seed) == raw_pub
    assert ke.ed25519_sign(seed, b"kubetee") == ref.sign(b"kubetee")
    # The keypair's SPKI digest is the DER SubjectPublicKeyInfo digest.
    spki = ref.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    assert ke._TeeKeypair(seed).spki_sha256 == hashlib.sha256(spki).hexdigest()


def test_keypair_signs_with_cryptography_not_reference(ke, monkeypatch):
    """The serving key never touches the variable-time reference code."""

    def _forbidden(*_a, **_k):
        raise AssertionError("reference Ed25519 used on the serving path")

    seed = bytes.fromhex("5a" * 32)
    expected_pub = ke.ed25519_public_key(seed)
    expected_sig = ke.ed25519_sign(seed, b"evidence")
    for name in ("ed25519_public_key", "ed25519_sign", "_ed_scalarmult"):
        monkeypatch.setattr(ke, name, _forbidden)
    pair = ke._TeeKeypair(seed)
    assert ke._b64u_decode(pair.x) == expected_pub
    assert pair.sign(b"evidence") == expected_sig
    assert not hasattr(pair, "_seed")


@pytest.mark.parametrize(
    "make_key",
    [
        lambda: rsa.generate_private_key(public_exponent=65537, key_size=2048),  # long-form lengths
        lambda: ec.generate_private_key(ec.SECP256R1()),
        ed25519.Ed25519PrivateKey.generate,  # short-form SPKI length
    ],
)
def test_x509_walk_matches_cryptography(ke, make_key):
    pem = _self_signed(make_key())
    spki_tlv, not_after = ke.cert_spki_and_not_after(pem)
    cert = x509.load_pem_x509_certificate(pem)
    ref_spki = cert.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    assert spki_tlv == ref_spki
    assert not_after == cert.not_valid_after_utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def test_initdata_vm_config(ke, monkeypatch, tmp_path):
    toml = (
        'algorithm = "sha384"\nversion = "0.1.0"\n\n[data]\n'
        "role = \"image-gen\"\n\"policy.rego\" = '''\npackage kubetee\n'''\n"
    )
    assert ke.load_initdata_text() is None
    assert ke.vm_config() is None

    blob = base64.urlsafe_b64encode(gzip.compress(toml.encode())).decode().rstrip("=")
    monkeypatch.setenv("KUBETEE_INITDATA_B64", blob)
    assert ke.load_initdata_text() == toml
    sha = hashlib.sha384(toml.encode()).hexdigest()
    assert ke.initdata_sha384() == sha
    cfg = ke.vm_config()
    assert cfg["initdata_toml"] == toml
    assert cfg["initdata_sha384"] == cfg["mrconfigid"] == sha
    assert cfg["role"] == "image-gen"
    assert cfg["files"] == {"policy.rego": "package kubetee\n"}
    assert hashlib.sha384((toml + " ").encode()).hexdigest() != cfg["mrconfigid"]

    # A corrupt blob yields no document, never a partial one.
    monkeypatch.setenv("KUBETEE_INITDATA_B64", "not-gzip")
    assert ke.load_initdata_text() is None
    monkeypatch.delenv("KUBETEE_INITDATA_B64")

    path = tmp_path / "initdata.toml"
    path.write_text(toml)
    monkeypatch.setattr(ke, "_INITDATA_TOML_PATH", str(path))
    assert ke.load_initdata_text() == toml


def test_fresh_report_data_and_nvat(ke):
    nonce = bytes.fromhex("cd" * 32)
    rd = ke.report_data_fresh('{"a":"b"}', nonce)
    assert rd[:32] == hashlib.sha256(b'{"a":"b"}').digest()
    assert rd[32:] == nonce
    with pytest.raises(ValueError):
        ke.report_data_fresh("{}", b"\x00" * 31)

    dev = ke._GpuDevice(
        "BLACKWELL", "GPU-1", b"\x11\x00body", "-----BEGIN CERTIFICATE-----\nAB\n-----END CERTIFICATE-----\n"
    )
    js = ke._gpus_nvat_json([dev], nonce)
    assert js == (
        '[{"arch":"BLACKWELL","certificate":"-----BEGIN CERTIFICATE-----\\nAB'
        '\\n-----END CERTIFICATE-----\\n","evidence":"EQBib2R5","nonce":"' + ("cd" * 32) + '"}]'
    )
    digest = ke._evidence_digest(js, nonce)
    assert digest == "sha256:" + hashlib.sha256(js.encode() + b"\x00" + nonce).hexdigest()
    assert ke._evidence_digest(js, b"\x00" * 32) != digest


# ------------------------------------------------------------- envelopes


def _install_fakes(ke, cert_pem: bytes, seed: bytes, quote: bytes = b"hello-quote"):
    calls = []

    async def fake_aa(runtime_data_b64url):
        calls.append(runtime_data_b64url)
        return {"quote": base64.b64encode(quote).decode(), "cc_eventlog": "AAAA"}

    ke._aa_fetch = fake_aa
    ke._serving_cert = lambda: cert_pem
    ke._keypair = ke._TeeKeypair(seed)
    return calls


def test_epoch_envelope_contract(ke, cert_pem):
    seed = bytes.fromhex("11" * 32)
    calls = _install_fakes(ke, cert_pem, seed)

    env = asyncio.run(ke.evidence_envelope())
    assert env["role"] == "image-gen" and env["subject"] == "nim-terminator"
    assert env["tee"] == env["tee_type"] == "tdx"
    assert env["signature"] == "" and env["counter"] == 0
    assert env["bindings"]["report_data_statement"] == env["report_data_statement"]
    assert env["bindings"]["keyset_digest"] == "sha256:" + hashlib.sha256(ke.jcs(env["keyset"]).encode()).hexdigest()
    assert env["keyset"]["subject"] == "kubetee.attestation.v1/vllm-omni-backend"
    assert any(k.get("name") == "tee-pubkey" for k in env["keyset"]["signing_keys"])
    rd = base64.b64decode(env["report_data"])
    assert rd == ke.report_data(env["report_data_statement"])
    # The AA was asked for exactly this REPORTDATA.
    assert base64.urlsafe_b64decode(calls[0] + "==") == rd
    assert "vm_config" in env["evidence"] and env["evidence"]["vm_config"] is None

    nonce = "ab" * 32
    signed = asyncio.run(ke.evidence_envelope(nonce))
    assert signed["counter"] == 1 and signed["epoch_id"] == env["epoch_id"]
    sig_in = ke.signature_input(signed["quote"], nonce, signed["epoch_id"], signed["counter"])
    assert ke.ed25519_verify(ke.ed25519_public_key(seed), sig_in, base64.b64decode(signed["signature"]))
    assert asyncio.run(ke.evidence_envelope(nonce))["counter"] == 2
    assert len(calls) == 1  # one quote per epoch


def _fake_pynvml(nonce_echo, count=1, arch_cert=b"-----BEGIN CERTIFICATE-----\nAB\n-----END CERTIFICATE-----\n"):
    def report(handle, nonce):
        echoed = nonce_echo(nonce)
        body = b"\x11\x22\x33\x44" + echoed + b"signed-measurements"
        return SimpleNamespace(attestationReportSize=len(body), attestationReport=body)

    return SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetCount=lambda: count,
        nvmlDeviceGetHandleByIndex=lambda i: i,
        nvmlDeviceGetUUID=lambda h: f"GPU-{h}",
        nvmlDeviceGetConfComputeGpuAttestationReport=report,
        nvmlDeviceGetConfComputeGpuCertificate=lambda h: SimpleNamespace(
            attestationCertChain=arch_cert, attestationCertChainSize=len(arch_cert)
        ),
    )


def test_gpu_collector_binds_the_nonce(ke, monkeypatch):
    nonce = bytes.fromhex("ab" * 32)
    monkeypatch.setattr(ke, "_GPU_COUNT", 1)
    monkeypatch.setitem(sys.modules, "pynvml", _fake_pynvml(lambda n: n))
    devices = ke._collect_gpu_evidence(nonce)
    assert [d.uuid for d in devices] == ["GPU-0"]
    assert devices[0].evidence[4:36] == nonce
    assert devices[0].certificate.startswith("-----BEGIN CERTIFICATE-----")

    # A report that does not echo our nonce fails closed.
    monkeypatch.setitem(sys.modules, "pynvml", _fake_pynvml(lambda n: b"\x00" * 32))
    with pytest.raises(RuntimeError, match="binds nonce"):
        ke._collect_gpu_evidence(nonce)

    # A guest that sees a different GPU count than declared fails closed.
    monkeypatch.setitem(sys.modules, "pynvml", _fake_pynvml(lambda n: n, count=2))
    with pytest.raises(RuntimeError, match="expected 1 GPUs"):
        ke._collect_gpu_evidence(nonce)


def test_fresh_envelope_contract(ke, cert_pem, monkeypatch):
    nonce = bytes.fromhex("ab" * 32)
    calls = _install_fakes(ke, cert_pem, bytes.fromhex("22" * 32), quote=b"fresh-quote")
    monkeypatch.setattr(ke, "_GPU_COUNT", 1)
    monkeypatch.setitem(sys.modules, "pynvml", _fake_pynvml(lambda n: n))

    env = asyncio.run(ke.fresh_envelope(nonce.hex()))
    assert env["fresh"] is True and env["nonce"] == nonce.hex()
    assert env["gpu_count"] == 1
    rd = base64.b64decode(env["report_data"])
    assert rd == ke.report_data_fresh(env["report_data_statement"], nonce)
    assert base64.urlsafe_b64decode(calls[0] + "==") == rd
    assert '"nonce":"' + nonce.hex() + '"' in env["report_data_statement"]
    assert env["evidence_digest"] == ke._evidence_digest(env["gpus_json"], nonce)
    assert {"cpu_mint_ms", "gpu_collect_ms", "total_ms"} <= set(env["timing"])
    assert "vm_config" in env["evidence"]


def test_fresh_requests_are_serialized(ke, cert_pem, monkeypatch):
    """Concurrent fresh requests never mint quotes or collect GPUs in parallel."""
    _install_fakes(ke, cert_pem, bytes.fromhex("22" * 32))
    monkeypatch.setattr(ke, "_GPU_COUNT", 1)
    monkeypatch.setitem(sys.modules, "pynvml", _fake_pynvml(lambda n: n))
    in_flight = {"now": 0, "max": 0}
    real_aa, real_gpu = ke._aa_fetch, ke._collect_gpu_evidence

    async def slow_aa(runtime_data_b64url):
        in_flight["now"] += 1
        in_flight["max"] = max(in_flight["max"], in_flight["now"])
        try:
            await asyncio.sleep(0.02)
            return await real_aa(runtime_data_b64url)
        finally:
            in_flight["now"] -= 1

    def gpu(nonce):
        in_flight["now"] += 1
        in_flight["max"] = max(in_flight["max"], in_flight["now"])
        try:
            return real_gpu(nonce)
        finally:
            in_flight["now"] -= 1

    monkeypatch.setattr(ke, "_aa_fetch", slow_aa)
    monkeypatch.setattr(ke, "_collect_gpu_evidence", gpu)

    async def many():
        nonces = [f"{i:02x}" * 32 for i in range(4)]
        return await asyncio.gather(*(ke.fresh_envelope(n) for n in nonces))

    envs = asyncio.run(many())
    assert [e["nonce"] for e in envs] == [f"{i:02x}" * 32 for i in range(4)]
    assert in_flight["max"] == 1


@pytest.mark.parametrize(
    "blob",
    [
        b" " + bytes(range(1, 31)) + b"\n",  # raw seed that starts and ends with whitespace bytes
        bytes(range(32)),
        b"\t" * 32,
    ],
)
def test_raw_32_byte_seed_is_used_as_is(ke, monkeypatch, tmp_path, blob):
    assert len(blob) == 32
    path = tmp_path / "seed"
    path.write_bytes(blob)
    monkeypatch.setenv("KUBETEE_EVIDENCE_TEE_KEY", str(path))
    assert ke._load_seed() == blob


@pytest.mark.parametrize("text", ["ab" * 32, "AB" * 32 + "\n", "  " + "0f" * 32 + "\r\n"])
def test_hex_seed_ignores_surrounding_whitespace(ke, monkeypatch, tmp_path, text):
    path = tmp_path / "seed"
    path.write_text(text)
    monkeypatch.setenv("KUBETEE_EVIDENCE_TEE_KEY", str(path))
    assert ke._load_seed() == bytes.fromhex(text.strip())


@pytest.mark.parametrize("blob", [b"", b"x" * 31, b"x" * 33, b"zz" * 32, b"ab" * 31])
def test_bad_seed_file_is_refused(ke, monkeypatch, tmp_path, blob):
    path = tmp_path / "seed"
    path.write_bytes(blob)
    monkeypatch.setenv("KUBETEE_EVIDENCE_TEE_KEY", str(path))
    with pytest.raises(ValueError):
        ke._load_seed()


# ------------------------------------------------------------- the route


def _strict_args(cert_path: str, **overrides):
    values = dict(
        ssl_certfile=cert_path,
        ssl_keyfile="/certs/tls.key",
        ssl_ca_certs="/certs/ca.pem",
        ssl_cert_reqs=int(ssl.CERT_REQUIRED),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.fixture
def client(ke, cert_pem, tmp_path):
    cert_path = tmp_path / "tls.crt"
    cert_path.write_bytes(cert_pem)
    app = FastAPI()
    assert ke.register(app, _strict_args(str(cert_path)))
    _install_fakes(ke, cert_pem, bytes.fromhex("33" * 32))
    return TestClient(app)


@pytest.mark.parametrize(
    "overrides",
    [
        {"ssl_cert_reqs": int(ssl.CERT_NONE)},
        {"ssl_cert_reqs": int(ssl.CERT_OPTIONAL)},
        {"ssl_cert_reqs": None},
        {"ssl_ca_certs": None},
        {"ssl_certfile": None},
    ],
)
def test_not_registered_without_strict_mtls(ke, overrides):
    app = FastAPI()
    assert not ke.register(app, _strict_args("/certs/tls.crt", **overrides))
    assert TestClient(app).get("/kubetee/evidence").status_code == 404


def test_register_reads_the_serving_certificate(ke, cert_pem, tmp_path):
    cert_path = tmp_path / "tls.crt"
    cert_path.write_bytes(cert_pem)
    assert ke.register(FastAPI(), _strict_args(str(cert_path)))
    assert ke._serving_cert() == cert_pem
    cert_path.unlink()
    assert ke._serving_cert() is None


def test_route_relay_and_role_scope(client):
    ok = client.get("/kubetee/evidence")
    assert ok.status_code == 200 and ok.json()["signature"] == ""
    assert client.get("/kubetee/evidence", params={"role": "nim-terminator"}).status_code == 200
    unknown = client.get("/kubetee/evidence", params={"role": "image-gen"})
    assert unknown.status_code == 404 and unknown.json() == {"error": "unknown role"}


@pytest.mark.parametrize("nonce", ["", "ab", "zz" * 32, "ab" * 33, "ab" * 31 + "a"])
def test_route_rejects_malformed_nonce(client, nonce):
    response = client.get("/kubetee/evidence", params={"nonce": nonce})
    assert response.status_code == 400


def test_route_nonce_is_signed_and_normalised(ke, client):
    nonce = "AB" * 32
    response = client.get("/kubetee/evidence", params={"role": "nim-terminator", "nonce": nonce})
    assert response.status_code == 200
    env = response.json()
    assert "fresh" not in env  # MINT_FRESH off: cached-epoch Layer-2 signature
    sig_in = ke.signature_input(env["quote"], nonce.lower(), env["epoch_id"], env["counter"])
    assert ke.ed25519_verify(
        ke.ed25519_public_key(bytes.fromhex("33" * 32)), sig_in, base64.b64decode(env["signature"])
    )


def test_route_fresh_path_when_enabled(ke, client, monkeypatch):
    monkeypatch.setattr(ke, "_MINT_FRESH", True)
    monkeypatch.setattr(ke, "_GPU_COUNT", 1)
    monkeypatch.setitem(sys.modules, "pynvml", _fake_pynvml(lambda n: n))
    nonce = "cd" * 32
    env = client.get("/kubetee/evidence", params={"nonce": nonce}).json()
    assert env["fresh"] is True and env["nonce"] == nonce
    assert base64.b64decode(env["report_data"])[32:] == bytes.fromhex(nonce)
    # Without a nonce the cheap epoch path is served even when fresh is enabled.
    assert "fresh" not in client.get("/kubetee/evidence").json()


def test_route_fails_closed(ke, client, cert_pem, monkeypatch):
    async def aa_down(_):
        raise RuntimeError("aa/evidence HTTP 404")

    ke._epoch = None
    monkeypatch.setattr(ke, "_aa_fetch", aa_down)
    response = client.get("/kubetee/evidence")
    assert response.status_code == 503
    assert set(response.json()) == {"error"}

    async def no_quote(_):
        return {"quote": "", "cc_eventlog": None}

    monkeypatch.setattr(ke, "_aa_fetch", no_quote)
    assert client.get("/kubetee/evidence").status_code == 503

    monkeypatch.setattr(ke, "_serving_cert", lambda: None)
    assert client.get("/kubetee/evidence").status_code == 503

    # Fresh path: a GPU leg failure is a 503, never a CPU-only document.
    _install_fakes(ke, cert_pem, bytes.fromhex("33" * 32))
    monkeypatch.setattr(ke, "_MINT_FRESH", True)
    monkeypatch.setattr(ke, "_GPU_COUNT", 8)
    monkeypatch.setitem(sys.modules, "pynvml", _fake_pynvml(lambda n: n, count=1))
    assert client.get("/kubetee/evidence", params={"nonce": "ab" * 32}).status_code == 503
