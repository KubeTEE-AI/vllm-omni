# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""KubeTEE backend evidence relay: ``GET /kubetee/evidence`` (role-scoped).

Ported from the KubeTEE SGLang serving image (``sglang/srt/entrypoints/
kubetee_evidence.py``) so that a measured gateway reads the same evidence
contract from either backend. The envelope, request parameters and
fail-closed behaviour are byte-for-byte the same; only the serving
certificate lookup (``register``), the default keyset domain and the signing
backend (``cryptography``, constant-time; same deterministic signatures)
differ.

The route relays the in-guest attestation agent
(``127.0.0.1:8006/aa/evidence``, loopback only) over the mTLS listener. It is
registered only when the API server requires client certificates
(``--ssl-cert-reqs 2`` with ``--ssl-ca-certs``); the plain-HTTP health-only
listener (``kubetee_health``) never reaches it.

Two-layer freshness:

  Layer 1 (hardware epoch) -- one TD quote per epoch (TTL 300 s default).
  Its REPORTDATA is ``SHA-256(JCS(epoch_statement)) || 32 zero bytes`` over
  exactly::

      {"epoch_id":…, "issued_at":…, "valid_until":…,
       "keyset_digest":…, "purpose":"kubetee.attestation.v1"}

  (five strings; RFC 8785 JCS subset with string keys only, no numbers).
  ``keyset_digest`` commits the served keyset INCLUDING the per-boot
  ``tee-pubkey``, so the signing key is covered by the hardware quote.

  Layer 2 (caller freshness) -- Ed25519 signature by ``tee-pubkey`` over::

      SHA-256(quote_bytes) || SHA-256(nonce_32_bytes) || epoch_id_ascii ||
      counter_be64

  where ``counter`` is the monotonic per-epoch request counter served in the
  envelope. A cached quote is therefore not replayable for another caller or
  another request.

``tee-pubkey`` is generated in the guest at the first epoch mint (Ed25519
seed in memory, or a 32-byte seed file via ``KUBETEE_EVIDENCE_TEE_KEY``).
Being named in the epoch statement, it is bound into the hardware
report_data.

Envelope (the shape the gateway reads and relays verbatim)::

    {spec_version, tee, tee_type, role, subject, runtime_class, pod,
     epoch_id, issued_at, valid_until, report_data, report_data_statement,
     keyset, bindings, counter, quote, cc_eventlog,
     evidence: {quote, quote_report_data, event_log, vm_config},
     tee_pubkey, signature}

``vm_config`` carries the deployment configuration document (the measured
InitData TOML, verbatim) so a verifier recomputes its SHA-384 against
MRCONFIGID.

Fresh CPU + GPU evidence per caller nonce: when
``KUBETEE_EVIDENCE_MINT_FRESH=1`` and a ``?nonce=<64hex>`` is supplied, the
route does not sign over the cached epoch. It mints a fresh hardware quote
whose REPORTDATA is ``SHA-256(JCS(fresh_statement))`` in the first 32 bytes
and the caller nonce (32 bytes) in the second 32 bytes, then collects a
fresh nonce-bound SPDM ``GET_MEASUREMENTS`` report and the certificate chain
from each GPU (NVML), and serves the composite ``cpu`` + ``gpus`` document
with per-leg ``timing``. ``KUBETEE_EVIDENCE_GPU_COUNT`` is the GPU count the
guest must see (default 8); a mismatch fails closed.

Notes:
  * ``role`` is the measured InitData role (``KUBETEE_EVIDENCE_ROLE``,
    default ``image-gen``); ``subject`` is the contract role
    (``nim-terminator``). Both are served. The route refuses any other
    ``?role=``.
  * The TDX quote certificate chain is not carried (the AA evidence carries
    none); quote verification uses DCAP collateral.
  * A request without a nonce receives the epoch quote and no signature.

Signing uses ``cryptography``'s Ed25519 (constant-time). JCS, the X.509
walk (exactly the DER SubjectPublicKeyInfo and notAfter of the serving leaf)
and a pure-Python RFC 8032 reference are stdlib only; the reference is used
for verification and known-answer tests
(``tests/entrypoints/openai/test_kubetee_evidence.py``), never to sign.
Ed25519 is deterministic, so both give the same signature bytes.

Paths: only ``GET /kubetee/evidence`` is served. The SGLang backend's second
path, ``/v1/kubetee/evidence``, is not.

Fresh-evidence requests are serialized (one CPU quote mint and one GPU
collection at a time).

Fail-closed: AA failure or missing key material returns 503, never a
fabricated or partially bound evidence envelope.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
import ssl
import time
from typing import Any, Final

PURPOSE: Final = "kubetee.attestation.v1"
SPEC_VERSION: Final = "kubetee.attestation.v1"
TEE: Final = "tdx"
TEE_TYPE: Final = "tdx"
DEFAULT_ROLE: Final = "image-gen"
SUBJECT: Final = "nim-terminator"
RUNTIME_CLASS: Final = "kata-qemu-nvidia-gpu-tdx-runtime-rs"
DEFAULT_DOMAIN: Final = "vllm-omni-backend"

_AA_BASE: Final = os.environ.get("KUBETEE_AA_BASE", "http://127.0.0.1:8006")
_EPOCH_TTL_S: Final = float(os.environ.get("KUBETEE_EVIDENCE_EPOCH_TTL_S", "300"))
_ROLE: Final = os.environ.get("KUBETEE_EVIDENCE_ROLE", DEFAULT_ROLE)

# Fresh CPU+GPU per nonce. MINT_FRESH gates the expensive path (a
# fresh hardware quote + a fresh SPDM report per GPU per nonce); a deployment
# holds it off until the latency matrix is measured, then flips it on. GPU_COUNT
# defaults to 8 (the CC node shape); the collector self-detects at run time and
# fails closed on a mismatch. ARCH names the NVAT arch tag (HOPPER/BLACKWELL).
_MINT_FRESH: Final = os.environ.get("KUBETEE_EVIDENCE_MINT_FRESH", "0") == "1"
_GPU_COUNT: Final = int(os.environ.get("KUBETEE_EVIDENCE_GPU_COUNT", "8"))
_GPU_ARCH: Final = os.environ.get("KUBETEE_EVIDENCE_GPU_ARCH", "BLACKWELL")

_NONCE_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_PEM_CERT_BEGIN: Final = "-----BEGIN CERTIFICATE-----"
_PEM_CERT_END: Final = b"-----END CERTIFICATE-----"

# fastapi/aiohttp exist in the serving image but not in pure-logic contexts
# (the conformance test). Import them lazily so the encoding and reference
# code above is importable with the stdlib alone.
try:  # pragma: no cover - exercised in the serving image
    from fastapi import APIRouter
    from fastapi.responses import JSONResponse

    router: Any = APIRouter()
except ImportError:  # pragma: no cover - pure-logic test contexts
    router = None


# ------------------------------------------------- initdata (vm_config source)

# The measured InitData TOML, delivered WITH the evidence so a verifier
# recomputes its hash and compares it to the quote's MRCONFIGID (the exact
# document the firmware consumed at launch). Same contract as the
# gateway's evidence.vm_config: the document travels verbatim; the digest
# landing in MRCONFIGID is SHA-384 of its exact bytes (Kata 4.4 initdata).
# Sourced from the KUBETEE_INITDATA_B64 env (gzip+base64 of the exact TOML,
# the cc_init_data blob plumbing the gateway already uses) or a file path.
_INITDATA_B64_ENV: Final = "KUBETEE_INITDATA_B64"
_INITDATA_TOML_PATH: Final = os.environ.get(
    "KUBETEE_INITDATA_PATH", "/run/confidential-containers/initdata/initdata.toml"
)
_INITDATA_FILE_KEYS: Final = ("aa.toml", "cdh.toml", "policy.rego")


def _b64u_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def load_initdata_text() -> str | None:
    """The measured initdata TOML as exact text, from the env blob or file.

    Exact text matters: the served document must hash back to MRCONFIGID
    byte-for-byte, so it is never re-serialized from a parsed form.
    """
    encoded = os.environ.get(_INITDATA_B64_ENV)
    if encoded:
        try:
            import gzip

            return gzip.decompress(_b64u_decode(encoded.strip())).decode("utf-8")
        except Exception:
            return None
    try:
        with open(_INITDATA_TOML_PATH, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def initdata_sha384() -> str | None:
    """SHA-384 of the exact InitData TOML (TDX MRCONFIGID source)."""
    text = load_initdata_text()
    if text is None:
        return None
    return hashlib.sha384(text.encode("utf-8")).hexdigest()


def vm_config() -> dict[str, Any] | None:
    """``evidence.vm_config`` — the deployment configuration document.

    Self-reported composition anchored to the hardware: on TDX the quote's
    MRCONFIGID IS SHA-384 of ``initdata_toml`` (Kata 4.4), so a verifier that
    receives this document recomputes the hash and checks it against
    ``tdinfo.mrconfigid`` directly. ``files`` (parsed ``data`` keys) is a
    readability aid — the normative binding is over ``initdata_toml`` alone.
    None only when no initdata is available to the guest at all.
    """
    text = load_initdata_text()
    if text is None:
        return None
    sha = hashlib.sha384(text.encode("utf-8"))
    out: dict[str, Any] = {
        "algorithm": "sha384",
        "initdata_toml": text,
        "initdata_sha384": sha.hexdigest(),
        "mrconfigid": sha.hexdigest(),
    }
    try:
        import tomllib

        initdata = tomllib.loads(text)
    except Exception:
        return out
    out["version"] = initdata.get("version")
    data = initdata.get("data")
    if isinstance(data, dict):
        out["role"] = data.get("role")
        out["files"] = {k: data[k] for k in _INITDATA_FILE_KEYS if k in data}
    return out


# ---------------------------------------------------------------- JCS (subset)


def _jcs_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def jcs(obj: str | dict[str, Any] | tuple[Any, ...]) -> str:
    """RFC 8785 canonical JSON for the attestation input class.

    Identical semantics to the gateway binding (kubetee_binding.jcs):
    objects with keys sorted by UTF-16 code units (NOT code-point order — an
    astral-plane key sorts by its surrogate pair, see the KATs), arrays,
    well-formed strings; numbers/booleans/null are rejected — the statements
    hashed into report_data never contain them.
    """
    if isinstance(obj, str):
        return _jcs_string(obj)
    if isinstance(obj, dict):
        items = sorted(obj.items(), key=lambda kv: kv[0].encode("utf-16-be"))
        return "{" + ",".join(_jcs_string(k) + ":" + jcs(v) for k, v in items) + "}"
    if isinstance(obj, tuple):
        return "[" + ",".join(jcs(v) for v in obj) + "]"
    raise TypeError(f"JCS: unsupported type {type(obj).__name__}; objects, arrays and strings only")


def report_data(statement: str) -> bytes:
    """SHA-256 of the exact statement bytes, zero-padded to 64 bytes.

    Verifiers hash the SERVED ``report_data_statement`` bytes the same way;
    never re-canonicalize.
    """
    return hashlib.sha256(statement.encode("utf-8")).digest() + b"\x00" * 32


# ------------------------------------------------------ X.509 walk (stdlib)


def _pem_cert_der(cert_pem: bytes) -> bytes:
    """DER bytes of the FIRST PEM certificate block (the serving leaf)."""
    text = cert_pem.decode("ascii")
    begin = text.index(_PEM_CERT_BEGIN)
    end = text.index("-----END CERTIFICATE-----", begin)
    b64 = text[begin + len(_PEM_CERT_BEGIN) : end]
    return base64.b64decode("".join(b64.split()))


def _der_read_tlv(der: bytes, offset: int) -> tuple[int, int, int, int]:
    """(tag, tlv_start, content_start, content_end) of the TLV at ``offset``."""
    tag = der[offset]
    length = der[offset + 1]
    start = offset + 2
    if length & 0x80:
        n = length & 0x7F
        length = int.from_bytes(der[start : start + n], "big")
        start += n
    return tag, offset, start, start + length


def _der_children(der: bytes, start: int, end: int):
    """Yield (tag, tlv_start, content_start, content_end) for each child TLV."""
    offset = start
    while offset < end:
        tag, tlv_start, cstart, cend = _der_read_tlv(der, offset)
        yield tag, tlv_start, cstart, cend
        offset = cend


def cert_spki_and_not_after(cert_pem: bytes) -> tuple[bytes, str]:
    """(DER SubjectPublicKeyInfo TLV, notAfter RFC3339) of the leaf.

    Minimal DER walk of Certificate -> tbsCertificate -> [version] serial
    signature issuer validity subject subjectPublicKeyInfo. The SPKI is
    hashed exactly as the verifier does: SHA-256 over the complete DER TLV,
    matching ``openssl pkey -pubin -outform DER`` on the same certificate.
    """
    der = _pem_cert_der(cert_pem)
    # Certificate ::= SEQUENCE { tbsCertificate, signatureAlgorithm, signatureValue }
    _, _, cert_body_start, _ = _der_read_tlv(der, 0)
    # tbsCertificate is the FIRST child of the Certificate sequence body.
    _, _, tbs_start, tbs_end = next(_der_children(der, cert_body_start, len(der)))
    fields = list(_der_children(der, tbs_start, tbs_end))
    # [0] EXPLICIT version is context-tagged (0xA0); skip it when present.
    if fields and fields[0][0] == 0xA0:
        fields = fields[1:]
    # serial(2) signature(2) issuer(0x30) validity(0x30) subject(0x30) spki(0x30)
    _, _, validity_start, validity_end = fields[3]
    _, spki_start, _, spki_end = fields[5]

    times = list(_der_children(der, validity_start, validity_end))
    _, _, not_after_start, not_after_end = times[1]
    not_after_raw = der[not_after_start:not_after_end].decode("ascii")
    # UTCTime (YYMMDDHHMMSSZ) or GeneralizedTime (YYYYMMDDHHMMSSZ).
    fmt = "%Y%m%d%H%M%SZ" if len(not_after_raw) == 15 else "%y%m%d%H%M%SZ"
    not_after = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.strptime(not_after_raw, fmt))

    return der[spki_start:spki_end], not_after


# ----------------------------------------------------- Ed25519 (RFC 8032)
#
# Pure-Python reference implementation. It is variable-time and is NOT used
# to sign on the serving path: ``_TeeKeypair`` signs with ``cryptography``
# (constant-time). Ed25519 is deterministic, so both produce the same bytes;
# the reference is kept for the known-answer tests and for verification.


_P: Final = 2**255 - 19
_L: Final = 2**252 + 27742317777372353535851937790883648493
_D: Final = (-121665 * pow(121666, _P - 2, _P)) % _P
_SQRT_M1: Final = pow(2, (_P - 1) // 4, _P)


def _xrecover(y: int) -> int:
    xx = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P)
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P != 0:
        x = (x * _SQRT_M1) % _P
    if x % 2 != 0:
        x = _P - x
    return x


_BY: Final = 4 * pow(5, _P - 2, _P)
_BX: Final = _xrecover(_BY)
_B: Final = (_BX, _BY, 1, (_BX * _BY) % _P)  # extended homogeneous coords
_NEUTRAL: Final = (0, 1, 1, 0)


def _ed_add(p: tuple[int, int, int, int], q: tuple[int, int, int, int]):
    """Extended-coordinate point addition (add-2008-hwcd-3)."""
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = (y1 - x1) * (y2 - x2) % _P
    b = (y1 + x1) * (y2 + x2) % _P
    c = 2 * t1 * t2 * _D % _P
    d = 2 * z1 * z2 % _P
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _ed_scalarmult(point, scalar: int):
    result = _NEUTRAL
    while scalar > 0:
        if scalar & 1:
            result = _ed_add(result, point)
        point = _ed_add(point, point)
        scalar >>= 1
    return result


def _ed_compress(point) -> bytes:
    x, y, z, _ = point
    zinv = pow(z, _P - 2, _P)
    x = x * zinv % _P
    y = y * zinv % _P
    return int.to_bytes(y | ((x & 1) << 255), 32, "little")


def _ed_decompress(data: bytes):
    if len(data) != 32:
        raise ValueError("point must be 32 bytes")
    y_int = int.from_bytes(data, "little")
    sign = y_int >> 255
    y = y_int & ((1 << 255) - 1)
    if y >= _P:
        raise ValueError("point y out of range")
    x = _xrecover(y)
    if x & 1 != sign:
        x = _P - x
    return (x, y, 1, x * y % _P)


def _ed_expand(seed: bytes) -> tuple[int, bytes]:
    if len(seed) != 32:
        raise ValueError("Ed25519 seed must be 32 bytes")
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:]


def ed25519_public_key(seed: bytes) -> bytes:
    """RFC 8032 public key (32 bytes) from a 32-byte seed."""
    a, _ = _ed_expand(seed)
    return _ed_compress(_ed_scalarmult(_B, a))


def ed25519_sign(seed: bytes, message: bytes) -> bytes:
    """Deterministic RFC 8032 Ed25519 signature (64 bytes); reference only."""
    a, prefix = _ed_expand(seed)
    big_a = _ed_compress(_ed_scalarmult(_B, a))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _L
    big_r = _ed_compress(_ed_scalarmult(_B, r))
    k = int.from_bytes(hashlib.sha512(big_r + big_a + message).digest(), "little") % _L
    s = (r + k * a) % _L
    return big_r + s.to_bytes(32, "little")


def ed25519_verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """RFC 8032 Ed25519 verification (used by the conformance test)."""
    if len(signature) != 64 or len(public_key) != 32:
        return False
    try:
        big_a = _ed_decompress(public_key)
        big_r = _ed_decompress(signature[:32])
    except ValueError:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    k = int.from_bytes(hashlib.sha512(signature[:32] + public_key + message).digest(), "little") % _L
    left = _ed_scalarmult(_B, s)
    right = _ed_add(big_r, _ed_scalarmult(big_a, k))
    return _ed_compress(left) == _ed_compress(right)


# ------------------------------------------------------------- tee-pubkey


class _TeeKeypair:
    """Per-boot in-guest Ed25519 evidence-signing key (the ``tee-pubkey``).

    Generated in the guest at first use (os.urandom) or loaded from a 32-byte
    seed file (or 64-hex text) at ``KUBETEE_EVIDENCE_TEE_KEY``. Its public
    half rides in the served keyset's ``signing_keys`` and is thereby
    committed by ``keyset_digest`` into the hardware REPORTDATA.
    """

    def __init__(self, seed: bytes | None = None) -> None:
        # Constant-time signing; without ``cryptography`` this raises and the
        # route fails closed (503).
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        if seed is not None and len(seed) != 32:
            raise ValueError("tee-pubkey seed must be 32 bytes")
        self._key: Final = Ed25519PrivateKey.from_private_bytes(seed if seed is not None else os.urandom(32))
        raw_pub = self._key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        self.x: Final = base64.urlsafe_b64encode(raw_pub).decode("ascii").rstrip("=")
        self.spki_sha256: Final = hashlib.sha256(_spki_tlv(raw_pub)).hexdigest()

    def jwk(self) -> dict[str, str]:
        return {"name": "tee-pubkey", "kty": "OKP", "crv": "Ed25519", "alg": "EdDSA", "use": "sig", "x": self.x}

    def sign(self, message: bytes) -> bytes:
        return self._key.sign(message)


def _spki_tlv(raw_pub: bytes) -> bytes:
    """DER SubjectPublicKeyInfo TLV for a raw Ed25519 public key.

    SPKI = SEQUENCE { AlgorithmIdentifier { id-Ed25519 }, BIT STRING pubkey };
    id-Ed25519 = 1.3.101.112 = OID 06 03 2B 65 70, so the AlgorithmIdentifier
    is 30 05 06 03 2B 65 70 (RFC 8410). ``spki_sha256`` is not served; it is
    kept correct for any verifier that pins the tee-pubkey by SPKI.
    """
    alg = bytes.fromhex("300506032b6570")
    bitstring = b"\x03" + bytes([len(raw_pub) + 1]) + b"\x00" + raw_pub
    content = alg + bitstring
    return b"\x30" + bytes([len(content)]) + content


def _load_seed() -> bytes | None:
    """Seed from ``KUBETEE_EVIDENCE_TEE_KEY``: exactly 32 raw bytes, or 64 hex.

    A 32-byte file is the raw seed as is (any byte value, whitespace
    included); otherwise the file is text, 64 hex digits, surrounding
    whitespace ignored.
    """
    path = os.environ.get("KUBETEE_EVIDENCE_TEE_KEY", "")
    if not path:
        return None
    with open(path, "rb") as f:
        blob = f.read()
    if len(blob) == 32:
        return blob
    text = blob.strip()
    if re.fullmatch(rb"[0-9a-fA-F]{64}", text):
        return bytes.fromhex(text.decode("ascii"))
    raise ValueError("KUBETEE_EVIDENCE_TEE_KEY must be 32 raw bytes or 64 hex")


_keypair: _TeeKeypair | None = None
_keypair_lock: Final = asyncio.Lock()


async def _tee_keypair() -> _TeeKeypair:
    global _keypair
    if _keypair is None:
        async with _keypair_lock:
            if _keypair is None:
                _keypair = _TeeKeypair(_load_seed())
    return _keypair


# ------------------------------------------------------------- keyset


def _tls_keyset(domain: str, cert_pem: bytes, keypair: _TeeKeypair) -> dict[str, Any]:
    """Served keyset: TLS leaf identity + the committed ``tee-pubkey``.

    Same shape as the gateway's kubetee_binding.keyset_from_cert_pem (whose
    ``spki_sha256`` is SHA-256 of the DER SubjectPublicKeyInfo), with
    ``signing_keys`` carrying the per-boot tee-pubkey (empty on the gateway).
    Tuples serialize as JSON arrays and are JCS-stable.
    """
    spki_tlv, not_after = cert_spki_and_not_after(cert_pem)
    return {
        "subject": f"{SPEC_VERSION}/{domain}",
        "not_after": not_after,
        "tls_public_keys": ({"domain": domain, "spki_sha256": hashlib.sha256(spki_tlv).hexdigest()},),
        "signing_keys": (keypair.jwk(),),
        "e2ee_keys": (),
    }


# The serving certificate path, set by ``register`` from ``--ssl-certfile``.
_ssl_certfile: str | None = None


def _serving_cert() -> bytes | None:
    path = _ssl_certfile
    if not path:
        return None
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


# ------------------------------------------------------------- epoch mint


async def _aa_fetch(runtime_data_b64url: str) -> dict[str, Any]:
    """GET the in-guest attestation-agent evidence (loopback-only).

    Returns {"quote": <b64 str>, "cc_eventlog": <b64 str|None>} — the CoCo
    AA TdxEvidence envelope (content-type octet-stream, body JSON).
    """
    import aiohttp

    url = f"{_AA_BASE}/aa/evidence?runtime_data={runtime_data_b64url}&encoding=base64"
    async with aiohttp.ClientSession() as session:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
            if resp.status != 200:
                raise RuntimeError(f"aa/evidence HTTP {resp.status}")
            return json.loads(await resp.read())


# ---------------------------------------------------- fresh CPU+GPU


def report_data_fresh(statement: str, nonce: bytes) -> bytes:
    """REPORTDATA for the fresh per-nonce quote: SHA-256(statement) || nonce.

    Binds BOTH the fresh statement and the CALLER nonce into the CPU TDX quote's
    64-byte REPORTDATA. This is the strong-freshness marker — a verifier reads
    ``report_data[32:]`` and requires it to equal the caller's 32-byte nonce
    (the cached-epoch path pads those 32 bytes with zeros instead).
    """
    if len(nonce) != 32:
        raise ValueError("caller nonce must be 32 bytes")
    return hashlib.sha256(statement.encode("utf-8")).digest() + nonce


class _GpuDevice:
    __slots__ = ("arch", "uuid", "evidence", "certificate")

    def __init__(self, arch: str, uuid: str, evidence: bytes, certificate: str) -> None:
        self.arch, self.uuid, self.evidence, self.certificate = arch, uuid, evidence, certificate


def _collect_gpu_evidence(nonce: bytes) -> list[_GpuDevice]:
    """Collect a fresh nonce-bound SPDM report + cert chain from EACH GPU.

    Transport: NVIDIA NVML confidential-compute attestation
    (``nvmlDeviceGetConfComputeGpuAttestationReport(handle, nonce_bytes)`` -> the
    signed SPDM GET_MEASUREMENTS report; the device cert chain via
    ``nvmlDeviceGetConfComputeGpuCertificate``). Mirrors NVIDIA nvtrust
    ``collect_gpu_evidence_remote`` output shape (``arch``/``evidence``/
    ``certificate`` per device) — the exact input CoCo Trustee's
    ``devices_to_nvat_json`` / NRAS appraiser consumes.

    Fail closed: the in-report nonce must echo the requested nonce for every GPU
    (``nonce_in_report`` — the report's request section carries the nonce at
    [4:36]); any mismatch, missing GPU, or NVML error raises rather than return a
    partial or wrongly bound set. Runs 8 serialized NVML firmware round-trips on the
    serving GPU guest (the expensive leg — priced in ``timing.gpu_collect``).
    """
    try:
        import pynvml  # NVIDIA official NVML bindings (nvidia-ml-py)
    except Exception as exc:  # not in a GPU guest / NVML absent
        raise RuntimeError(f"NVML unavailable for GPU evidence: {exc}") from exc

    pynvml.nvmlInit()
    try:
        count = pynvml.nvmlDeviceGetCount()
        if count != _GPU_COUNT:
            raise RuntimeError(f"expected {_GPU_COUNT} GPUs, NVML reports {count}")
        devices: list[_GpuDevice] = []
        for i in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            uuid = pynvml.nvmlDeviceGetUUID(handle)
            # Signed nonce-bound SPDM report (request || signed response).
            rep = pynvml.nvmlDeviceGetConfComputeGpuAttestationReport(handle, nonce)
            size = int(rep.attestationReportSize)
            evidence = bytes(rep.attestationReport[:size])
            # Device certificate chain (leaf-first PEM), as nvtrust extracts.
            cert = pynvml.nvmlDeviceGetConfComputeGpuCertificate(handle)
            certificate = _cert_chain_pem(cert)
            # Self-check the report echoes OUR nonce (fail closed).
            echoed = evidence[4:36] if len(evidence) >= 36 else b""
            if echoed != nonce:
                raise RuntimeError(f"GPU {uuid} report binds nonce {echoed.hex()}, not {nonce.hex()}")
            devices.append(_GpuDevice(_GPU_ARCH, uuid, evidence, certificate))
        return devices
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _cert_chain_pem(cert) -> str:
    """The device attestation cert chain (PEM stack, leaf-first) from NVML.

    ``nvmlDeviceGetConfComputeGpuCertificate`` returns
    ``attestationCertChain`` (bytes) + ``attestationCertChainSize`` — and the
    chain is ALREADY a PEM stack (NVIDIA nvtrust ``gpu_cert_chains`` just
    ``.decode()``s it and splits the PEM blocks). So we return it verbatim when
    it carries PEM armor. Only if the buffer is raw concatenated DER (no PEM
    armor) do we split the DER SEQUENCE TLVs and PEM-encode each — and if that
    split is ambiguous we fall back to a single PEM block rather than guess a
    boundary (fail closed to one cert, never a malformed PEM).
    """
    raw = bytes(cert.attestationCertChain[: int(cert.attestationCertChainSize)])
    text = raw.decode("ascii", "replace")
    if "-----BEGIN CERTIFICATE-----" in text:
        return text if text.endswith("\n") else text + "\n"
    # Raw concatenated DER fallback: split SEQUENCE (0x30) TLVs, PEM-encode each.
    chunks: list[bytes] = []
    off = 0
    while off < len(raw):
        if raw[off] != 0x30 or off + 1 >= len(raw):
            break
        ln = raw[off + 1]
        hdr = 2
        if ln & 0x80:
            n = ln & 0x7F
            if off + 2 + n > len(raw):
                break
            ln = int.from_bytes(raw[off + 2 : off + 2 + n], "big")
            hdr = 2 + n
        end = off + hdr + ln
        if end > len(raw):
            break
        chunks.append(raw[off:end])
        off = end
    if not chunks:
        chunks = [raw]
    return "".join(
        "-----BEGIN CERTIFICATE-----\n" + base64.b64encode(c).decode("ascii") + "\n-----END CERTIFICATE-----\n"
        for c in chunks
    )


class _Epoch:
    __slots__ = (
        "epoch_id",
        "issued_at",
        "valid_until",
        "valid_until_epoch",
        "statement",
        "keyset_digest_value",
        "keyset",
        "report_data",
        "quote",
        "cc_eventlog",
        "counter",
    )

    def __init__(self, **kw: Any) -> None:
        for k, v in kw.items():
            setattr(self, k, v)


_epoch: _Epoch | None = None
_mint_lock: Final = asyncio.Lock()
_epoch_seq: int = 0


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


async def _mint_epoch() -> _Epoch:
    """Mint one hardware quote and seal an epoch statement in its REPORTDATA.

    Single-flight: concurrent requests share one mint. ``epoch_id`` is unique
    per mint (``<unix_ns>-<seq>``) so no statement is ever reused across
    mints. The statement is JCS-serialized (keys sorted by UTF-16 units).
    """
    global _epoch, _epoch_seq
    async with _mint_lock:
        now = time.time()
        if _epoch is not None and now < _epoch.valid_until_epoch:
            return _epoch

        keypair = await _tee_keypair()
        cert_pem = _serving_cert()
        if not cert_pem:
            raise RuntimeError("serving certificate unavailable for the keyset")
        domain = os.environ.get("KUBETEE_EVIDENCE_DOMAIN", DEFAULT_DOMAIN)
        keyset = _tls_keyset(domain, cert_pem, keypair)
        digest = "sha256:" + hashlib.sha256(jcs(keyset).encode("utf-8")).hexdigest()

        _epoch_seq += 1
        epoch_id = f"{int(now * 1e9)}-{_epoch_seq}"
        issued_at = _iso(now)
        valid_until = _iso(now + _EPOCH_TTL_S)
        statement = jcs(
            {
                "epoch_id": epoch_id,
                "issued_at": issued_at,
                "valid_until": valid_until,
                "keyset_digest": digest,
                "purpose": PURPOSE,
            }
        )
        rd = report_data(statement)
        rd_b64url = base64.urlsafe_b64encode(rd).decode("ascii").rstrip("=")
        evidence = await _aa_fetch(rd_b64url)
        quote = evidence.get("quote")
        if not isinstance(quote, str) or not quote:
            raise RuntimeError("aa/evidence returned no quote")

        _epoch = _Epoch(
            epoch_id=epoch_id,
            issued_at=issued_at,
            valid_until=valid_until,
            valid_until_epoch=now + _EPOCH_TTL_S,
            statement=statement,
            keyset_digest_value=digest,
            keyset=keyset,
            report_data=rd,
            quote=quote,
            cc_eventlog=evidence.get("cc_eventlog"),
            counter=0,
        )
        return _epoch


# ------------------------------------------------------------- signature


def signature_input(quote_b64: str, nonce_hex: str, epoch_id: str, counter: int) -> bytes:
    """Normative Layer-2 signature input (see module docstring).

    SHA-256(quote_bytes) || SHA-256(nonce_32_bytes) || epoch_id || counter(8B).
    Byte-identical to the SGLang backend and to the client verification steps.
    """
    nonce = (nonce_hex or "").strip().lower()
    if not _NONCE_RE.match(nonce):
        raise ValueError("nonce must be exactly 64 hex characters")
    quote_bytes = base64.b64decode(quote_b64 + "=" * (-len(quote_b64) % 4))
    return (
        hashlib.sha256(quote_bytes).digest()
        + hashlib.sha256(bytes.fromhex(nonce)).digest()
        + epoch_id.encode("ascii")
        + int(counter).to_bytes(8, "big")
    )


# ------------------------------------------------------------- envelope


async def evidence_envelope(nonce: str | None = None) -> dict[str, Any]:
    """The self-describing evidence envelope (contract shape)."""
    ep = await _mint_epoch()
    keypair = await _tee_keypair()

    counter = 0
    signature = ""
    if nonce is not None:
        ep.counter += 1
        counter = ep.counter
        sig_input = signature_input(ep.quote, nonce, ep.epoch_id, counter)
        signature = base64.b64encode(keypair.sign(sig_input)).decode("ascii")

    rd_b64 = base64.b64encode(ep.report_data).decode("ascii")
    return {
        "spec_version": SPEC_VERSION,
        "tee": TEE,
        "tee_type": TEE_TYPE,
        "role": _ROLE,
        "subject": SUBJECT,
        "runtime_class": RUNTIME_CLASS,
        "pod": os.environ.get("HOSTNAME", ""),
        "epoch_id": ep.epoch_id,
        "issued_at": ep.issued_at,
        "valid_until": ep.valid_until,
        "report_data": rd_b64,
        "report_data_statement": ep.statement,
        "keyset": ep.keyset,
        "bindings": {
            "version": SPEC_VERSION,
            "report_data_statement": ep.statement,
            "keyset_digest": ep.keyset_digest_value,
        },
        "counter": counter,
        "quote": ep.quote,
        "cc_eventlog": ep.cc_eventlog,
        "evidence": {
            "quote": ep.quote,
            "quote_report_data": rd_b64,
            "event_log": ep.cc_eventlog,
            # The deployment configuration document (measured InitData TOML).
            "vm_config": vm_config(),
        },
        "tee_pubkey": keypair.jwk(),
        "signature": signature,
    }


def _gpus_nvat_json(devices: list[_GpuDevice], nonce: bytes) -> str:
    """NVAT array — byte-identical to kubetee_gpu_evidence.devices_to_nvat_json
    (Trustee ``nvat.rs`` input): upper arch, lower-hex nonce, base64 evidence,
    verbatim PEM certificate, compact separators + sorted keys."""
    entries = [
        {
            "arch": d.arch.strip().upper(),
            "nonce": nonce.hex(),
            "evidence": base64.b64encode(d.evidence).decode("ascii"),
            "certificate": d.certificate,
        }
        for d in devices
    ]
    return json.dumps(entries, separators=(",", ":"), sort_keys=True)


def _evidence_digest(gpus_json: str, nonce: bytes) -> str:
    """sha256(gpus_json || 0x00 || nonce) — deterministic, nonce-sensitive."""
    h = hashlib.sha256()
    h.update(gpus_json.encode("utf-8"))
    h.update(b"\x00")
    h.update(nonce)
    return "sha256:" + h.hexdigest()


_fresh_lock: Final = asyncio.Lock()


async def fresh_envelope(nonce_hex: str) -> dict[str, Any]:
    """Fresh CPU + GPU evidence bound to the caller nonce, one request at a time.

    Concurrent requests wait: each one mints its own CPU quote and runs the
    GPU attestation calls, and those must not run in parallel.
    """
    async with _fresh_lock:
        return await _fresh_envelope(nonce_hex)


async def _fresh_envelope(nonce_hex: str) -> dict[str, Any]:
    """Fresh CPU + GPU evidence bound to the caller nonce (strong-freshness path).

    One nonce in -> a freshly-minted CPU TDX quote (caller nonce in
    REPORTDATA[32:]) + one fresh nonce-bound SPDM report per GPU + device cert
    chains + per-leg timing. Expensive (a CPU firmware mint + N GPU firmware
    round-trips), one-nonce-per-report, serialized on the serving guest — the
    measured-latency reason the deployment gates it behind
    ``KUBETEE_EVIDENCE_MINT_FRESH``.
    """
    nonce = bytes.fromhex(nonce_hex)  # route already validated 64-hex
    t_total = time.perf_counter()

    # ---- CPU: fresh quote with the caller nonce in REPORTDATA[32:] ----
    keypair = await _tee_keypair()
    cert_pem = _serving_cert()
    if not cert_pem:
        raise RuntimeError("serving certificate unavailable for the keyset")
    domain = os.environ.get("KUBETEE_EVIDENCE_DOMAIN", DEFAULT_DOMAIN)
    keyset = _tls_keyset(domain, cert_pem, keypair)
    digest = "sha256:" + hashlib.sha256(jcs(keyset).encode("utf-8")).hexdigest()
    now = time.time()
    epoch_id = f"{int(now * 1e9)}-fresh"
    issued_at = _iso(now)
    statement = jcs(
        {
            "epoch_id": epoch_id,
            "issued_at": issued_at,
            "keyset_digest": digest,
            "nonce": nonce_hex,  # caller nonce committed in the statement
            "purpose": PURPOSE,
        }
    )
    rd = report_data_fresh(statement, nonce)  # SHA-256(stmt) || caller nonce
    rd_b64url = base64.urlsafe_b64encode(rd).decode("ascii").rstrip("=")

    t_cpu = time.perf_counter()
    evidence = await _aa_fetch(rd_b64url)  # fresh CPU TDX quote (firmware)
    cpu_ms = (time.perf_counter() - t_cpu) * 1000
    quote = evidence.get("quote")
    if not isinstance(quote, str) or not quote:
        raise RuntimeError("aa/evidence returned no quote")

    # ---- GPU: fresh nonce-bound SPDM report per GPU + cert chains ----
    t_gpu = time.perf_counter()
    devices = await asyncio.to_thread(_collect_gpu_evidence, nonce)
    gpu_ms = (time.perf_counter() - t_gpu) * 1000

    gpus_json = _gpus_nvat_json(devices, nonce)
    rd_b64 = base64.b64encode(rd).decode("ascii")
    total_ms = (time.perf_counter() - t_total) * 1000

    return {
        "spec_version": SPEC_VERSION,
        "tee": TEE,
        "tee_type": TEE_TYPE,
        "role": _ROLE,
        "subject": SUBJECT,
        "runtime_class": RUNTIME_CLASS,
        "pod": os.environ.get("HOSTNAME", ""),
        "fresh": True,
        "nonce": nonce_hex,
        "epoch_id": epoch_id,
        "issued_at": issued_at,
        "report_data": rd_b64,
        "report_data_statement": statement,
        "keyset": keyset,
        "bindings": {
            "version": SPEC_VERSION,
            "report_data_statement": statement,
            "keyset_digest": digest,
        },
        "quote": quote,
        "cc_eventlog": evidence.get("cc_eventlog"),
        "evidence": {
            "quote": quote,
            "quote_report_data": rd_b64,
            "event_log": evidence.get("cc_eventlog"),
            # The deployment configuration document (measured InitData TOML).
            "vm_config": vm_config(),
        },
        "tee_pubkey": keypair.jwk(),
        # Composite CPU + 8-GPU (NVAT) — byte-identical to the collector module.
        "gpu_count": len(devices),
        "gpu_arch": _GPU_ARCH,
        "gpus": json.loads(gpus_json),
        "gpus_json": gpus_json,
        "evidence_digest": _evidence_digest(gpus_json, nonce),
        # Per-leg timing, measured in the guest.
        "timing": {
            "cpu_mint_ms": round(cpu_ms, 2),
            "gpu_collect_ms": round(gpu_ms, 2),
            "total_ms": round(total_ms, 2),
        },
    }


if router is not None:

    @router.get("/kubetee/evidence")
    async def get_evidence(role: str | None = None, nonce: str | None = None) -> Any:
        """Relay the guest's TDX evidence over the strict-mTLS listener.

        ``role`` scopes the route (the gateway fetches with
        ``?role=nim-terminator``); an unknown role is refused — role-scoped,
        not an open relay. With ``nonce`` (64 hex) the response also carries
        the Layer-2 ``signature``.
        """
        if role is not None and role != SUBJECT:
            return JSONResponse({"error": "unknown role"}, status_code=404)
        if nonce is not None:
            nonce = nonce.strip().lower()
            if not _NONCE_RE.match(nonce):
                return JSONResponse(
                    {"error": "nonce must be exactly 64 hex characters"},
                    status_code=400,
                )
        try:
            # Fresh CPU+GPU per caller nonce (strong-freshness path),
            # gated by KUBETEE_EVIDENCE_MINT_FRESH. A nonce-bearing request on a
            # gated-off deployment falls back to the cheap cached-epoch Layer-2
            # signature (T1) — never a half-collected fresh document.
            if nonce is not None and _MINT_FRESH:
                return await fresh_envelope(nonce)
            return await evidence_envelope(nonce)
        except Exception as e:  # fail closed — never fabricate evidence
            return JSONResponse({"error": f"evidence unavailable: {e}"}, status_code=503)


def register(app: Any, args: Any) -> bool:
    """Mount ``GET /kubetee/evidence`` on the API app; return whether it did.

    The route is mounted only when the listener requires client certificates
    (``--ssl-cert-reqs 2`` with ``--ssl-ca-certs`` and ``--ssl-certfile``):
    evidence is served to authenticated east-west callers only. Without strict
    mTLS the route does not exist (404), rather than serve evidence in the
    clear. The serving certificate is the one the keyset commits.
    """
    global _ssl_certfile
    if router is None:
        return False
    cert_reqs = getattr(args, "ssl_cert_reqs", None)
    if (
        cert_reqs is None
        or int(cert_reqs) != int(ssl.CERT_REQUIRED)
        or not getattr(args, "ssl_ca_certs", None)
        or not getattr(args, "ssl_certfile", None)
    ):
        return False
    _ssl_certfile = str(args.ssl_certfile)
    app.include_router(router)
    return True
