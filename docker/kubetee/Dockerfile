# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#
# KubeTEE overlay on the official vLLM-Omni v0.34.0 image.
#
# It replaces four installed modules and adds two new ones; nothing is
# compiled and no dependency changes. The base image is pinned by the digest
# of its multi-architecture index; this overlay is built for linux/amd64 only.
#
# Tripwires:
#   * before: the four modules that are replaced must be byte-identical to the
#     v0.34.0 tag, so the overlay is never laid over a different base;
#   * after: every overlaid file must equal the file in this checkout.
#
# A non-root user, vllm (uid/gid 10001, HOME /home/vllm), is created for
# deployments that set runAsUser: 10001. The default user stays root, as in
# the upstream image, until the serving path (JIT and compile caches,
# model cache paths) has been run as that user on a GPU.
#
# Built only by .github/workflows/kubetee-image-build.yaml.

ARG BASE_IMAGE=vllm/vllm-omni:v0.34.0@sha256:9ebe23bf849e2cc2c0d474db6fbb964ca81ba0cee912b8c21b4bd38b5d1c0791
FROM ${BASE_IMAGE}

ARG BASE_IMAGE
ARG SOURCE_COMMIT=unknown
ARG SOURCE_URL=https://github.com/KubeTEE-AI/vllm-omni

COPY docker/kubetee/upstream-v0.34.0.sha256 /opt/kubetee/upstream-v0.34.0.sha256
COPY vllm_omni/entrypoints/openai/api_server.py /opt/kubetee/overlay/vllm_omni/entrypoints/openai/api_server.py
COPY vllm_omni/entrypoints/openai/kubetee_evidence.py /opt/kubetee/overlay/vllm_omni/entrypoints/openai/kubetee_evidence.py
COPY vllm_omni/entrypoints/openai/kubetee_health.py /opt/kubetee/overlay/vllm_omni/entrypoints/openai/kubetee_health.py
COPY vllm_omni/entrypoints/cli/serve.py /opt/kubetee/overlay/vllm_omni/entrypoints/cli/serve.py
COPY vllm_omni/config/omni_config.py /opt/kubetee/overlay/vllm_omni/config/omni_config.py
COPY vllm_omni/entrypoints/duplex/warmup.py /opt/kubetee/overlay/vllm_omni/entrypoints/duplex/warmup.py

RUN set -eu; \
    site="$(python3 -c 'import importlib.util as u; print(list(u.find_spec("vllm_omni").submodule_search_locations)[0])')"; \
    test "$site" = /usr/local/lib/python3.12/dist-packages/vllm_omni; \
    overlay=/opt/kubetee/overlay/vllm_omni; \
    files="entrypoints/openai/api_server.py entrypoints/openai/kubetee_evidence.py entrypoints/openai/kubetee_health.py entrypoints/cli/serve.py config/omni_config.py entrypoints/duplex/warmup.py"; \
    for root in "$site" /app/vllm-omni/vllm_omni; do \
        if [ "$root" != "$site" ] && [ ! -d "$root" ]; then continue; fi; \
        (cd "$root" && sha256sum -c /opt/kubetee/upstream-v0.34.0.sha256); \
        for f in entrypoints/openai/kubetee_evidence.py entrypoints/openai/kubetee_health.py; do \
            test ! -e "$root/$f"; \
        done; \
        for f in $files; do \
            install -m 0644 "$overlay/$f" "$root/$f"; \
            cmp "$overlay/$f" "$root/$f"; \
        done; \
    done; \
    (cd "$overlay" && sha256sum $files) > /opt/kubetee/overlay.sha256; \
    (cd "$site" && sha256sum -c /opt/kubetee/overlay.sha256); \
    python3 -m py_compile $(for f in $files; do printf '%s/%s ' "$site" "$f"; done); \
    for m in kubetee_health kubetee_evidence; do \
        python3 -c 'import importlib.util as u, sys; s = u.spec_from_file_location(sys.argv[1], sys.argv[2]); m = u.module_from_spec(s); s.loader.exec_module(m); assert getattr(m, "router", True) is not None' \
            "$m" "$site/entrypoints/openai/$m.py"; \
    done; \
    find "$site/entrypoints" "$site/config" -name '__pycache__' -prune -exec rm -rf {} +; \
    rm -rf /opt/kubetee/overlay; \
    groupadd --gid 10001 vllm; \
    useradd --uid 10001 --gid 10001 --create-home --home-dir /home/vllm --shell /bin/sh vllm

LABEL org.opencontainers.image.source="${SOURCE_URL}" \
      org.opencontainers.image.revision="${SOURCE_COMMIT}" \
      org.opencontainers.image.base.name="${BASE_IMAGE}" \
      org.opencontainers.image.title="vllm-omni (KubeTEE overlay)" \
      org.opencontainers.image.description="vLLM-Omni v0.34.0 with a health-only listener and the KubeTEE evidence route" \
      org.opencontainers.image.licenses="Apache-2.0"
