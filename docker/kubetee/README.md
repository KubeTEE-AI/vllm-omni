# KubeTEE image: `ghcr.io/kubetee-ai/vllm-omni`

The official `vllm/vllm-omni:v0.34.0` image (pinned by digest) with six files
overlaid by `docker/kubetee/Dockerfile`; built, tested and, on a push to
`kubetee-v0.34.0`, published and signed by
`.github/workflows/kubetee-image.yaml` (which calls `kubetee-image-build.yaml`).

## Strict-mTLS serving

```text
--ssl-certfile <leaf> --ssl-keyfile <key> --ssl-ca-certs <ca> --ssl-cert-reqs 2
--health-only-port <port>
```

- With `--ssl-cert-reqs 2` the API listener requires a client certificate and
  refuses TLS versions below 1.3.
- `--health-only-port` adds a plain-HTTP listener on the same `--host` that
  answers only `GET /health` (404 otherwise, 400 for a malformed request line)
  with the API server's own health. At most 16 connections; request headers
  must arrive within 2 s of accept; one request per connection. Requires the
  four TLS flags above, a single API server, and no `--uds` or `--headless`.
- With TLS on the API port, the single-frontend duplex startup warmup is
  skipped (it self-connects over plain HTTP).

## Evidence route

`GET /kubetee/evidence` (parameters `role`, `nonce`) is mounted only in
strict-mTLS mode. Only this path is served; the SGLang backend's second path,
`/v1/kubetee/evidence`, is not. Environment:

| Variable | Meaning |
| --- | --- |
| `KUBETEE_EVIDENCE_MINT_FRESH=1` | Fresh CPU + GPU evidence for each `nonce` (serialized) |
| `KUBETEE_EVIDENCE_GPU_COUNT` | GPUs the guest must see (default 8) |
| `KUBETEE_EVIDENCE_ROLE` | Role served in the envelope (default `image-gen`) |
| `KUBETEE_INITDATA_B64` / `KUBETEE_INITDATA_PATH` | The deployment configuration document |
| `KUBETEE_EVIDENCE_TEE_KEY` | Optional seed file: exactly 32 raw bytes, or 64 hex digits |
| `KUBETEE_EVIDENCE_DOMAIN` | Keyset domain (default `vllm-omni-backend`) |

Any failure returns 503.

## User

Unchanged from upstream: the default user is root, and the base image has
vLLM's non-root user `vllm` (uid 2000, gid 0, `HOME=/home/vllm`, writable
`~/.cache`) for deployments that set `runAsUser: 2000`.
