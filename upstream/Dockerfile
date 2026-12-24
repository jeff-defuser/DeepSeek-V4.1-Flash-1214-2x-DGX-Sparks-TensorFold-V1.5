# TensorFold-Surgical (`dsv41-tensorfold-a`) — Native Zig 0.17.0 + sm_121a CUDA Engine
# Copyright 2026 Jeff (@jeff-defuser) and Contributors.
# Licensed under the Apache License, Version 2.0 (see ../NOTICE and ../../LICENSE).
#
# Adapted from MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/zig/Dockerfile (Apache-2.0)
# targeting ashhart/TensorFold @ 83b5b7f186570f74066f31454b43f499d54a8628 (Apache-2.0).
#
# Default BASE_IMAGE reuses the locally cached CUDA 13.5 + PyTorch + Triton + libibverbs ARM64
# container shared by both DGX Sparks (asus & msi), avoiding a 25 GiB nvcr.io pull and saving
# ~23 GiB of duplicate Docker layer storage on asus.

ARG BASE_IMAGE=vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
FROM ${BASE_IMAGE}

# Reset vLLM's Python entrypoint so TensorFold binaries execute directly.
ENTRYPOINT []
CMD ["/bin/bash"]

# Build tools + RDMA providers + ffmpeg/PyAV (for vision sidecar video frame extraction)
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
RUN apt-get update && apt-get install -y --no-install-recommends \
      git cmake make ca-certificates pkg-config xz-utils \
      libibverbs1 libibverbs-dev ibverbs-providers rdma-core ffmpeg \
    && pip install --no-cache-dir -i "${PIP_INDEX_URL}" av \
    && rm -rf /var/lib/apt/lists/*

# Mirror-first source fetch settings (tried in order before upstream fallback; all artifacts hash/commit-verified)
ARG ASSET_CACHE_URL=""
ARG GH_MIRRORS=""
ARG WEBP_MIRRORS=""

# Pinned Zig 0.17.0 (ARM64) — try local cache & community mirrors before ziglang.org
ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
ARG ZIG_MIRRORS="https://zig.linus.dev/zig https://pkg.machengine.org/zig"
RUN ok=0; \
    for base in ${ASSET_CACHE_URL} ${ZIG_MIRRORS} "https://ziglang.org/download/${ZIG_VERSION}"; do \
      [ -n "${base}" ] || continue; \
      url="${base%/}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz"; echo "zig: trying ${url}"; \
      if curl --connect-timeout 15 --max-time 300 --retry 3 --retry-delay 5 --retry-max-time 600 -fsSL -o /tmp/zig.tar.xz "${url}" && \
         echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c -; then ok=1; break; fi; \
      rm -f /tmp/zig.tar.xz; \
    done; \
    [ "$ok" = 1 ] || { echo "zig ${ZIG_VERSION}: no source served the pinned sha256" >&2; exit 1; }; \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz && \
    /opt/zig/zig version

# Build TurboJPEG 3.1.4.1 and libwebp 1.6.0 BEFORE surgical patches so S1 rebuilds stay cached
ARG BUILD_JOBS=2
ARG JPEG_TURBO_VERSION=3.1.4.1
ARG JPEG_TURBO_SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
ARG WEBP_VERSION=1.6.0
ARG WEBP_SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
RUN set -e; \
    fetch_sha256() { \
      out="$1"; sha="$2"; fname="$3"; upstream="$4"; mirrors="$5"; \
      ok=0; \
      for prefix in ${ASSET_CACHE_URL:+__CACHE__} ${mirrors} __UPSTREAM__; do \
        case "${prefix}" in \
          __CACHE__)    url="${ASSET_CACHE_URL%/}/${fname}" ;; \
          __UPSTREAM__) url="${upstream}" ;; \
          *)            url="${prefix%/}/${upstream}" ;; \
        esac; \
        echo "fetch: trying ${url}"; \
        if curl --connect-timeout 15 --max-time 300 --retry 3 --retry-delay 3 -fsSL -o "${out}" "${url}" && \
           echo "${sha}  ${out}" | sha256sum -c -; then ok=1; break; fi; \
        rm -f "${out}"; \
      done; \
      [ "${ok}" = 1 ] || { echo "fetch failed for ${fname}" >&2; return 1; }; \
    }; \
    mkdir -p /opt/tensorfold/lib /opt/tensorfold/share /opt/tensorfold/share/doc/tensorfold /codecs && cd /codecs && \
    fetch_sha256 jpeg.tar.gz "${JPEG_TURBO_SHA256}" "libjpeg-turbo-${JPEG_TURBO_VERSION}.tar.gz" \
      "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${JPEG_TURBO_VERSION}/libjpeg-turbo-${JPEG_TURBO_VERSION}.tar.gz" \
      "${GH_MIRRORS}" && \
    tar -xzf jpeg.tar.gz && \
    cmake -S "libjpeg-turbo-${JPEG_TURBO_VERSION}" -B jpeg-build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/codecs/jpeg-turbo -DCMAKE_INSTALL_LIBDIR=lib -DENABLE_STATIC=OFF && \
    cmake --build jpeg-build -j"${BUILD_JOBS}" --target install && \
    fetch_sha256 webp.tar.gz "${WEBP_SHA256}" "libwebp-${WEBP_VERSION}.tar.gz" \
      "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${WEBP_VERSION}.tar.gz" \
      "${WEBP_MIRRORS}" && \
    tar -xzf webp.tar.gz && \
    cmake -S "libwebp-${WEBP_VERSION}" -B webp-build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DCMAKE_INSTALL_PREFIX=/codecs/webp -DCMAKE_INSTALL_LIBDIR=lib -DWEBP_BUILD_ANIM_UTILS=OFF \
      -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF \
      -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF && \
    cmake --build webp-build -j"${BUILD_JOBS}" --target install && \
    cp -P /codecs/jpeg-turbo/lib/libturbojpeg.so.0* /codecs/webp/lib/libwebpdecoder.so.3* /opt/tensorfold/lib/ && \
    rm -rf /codecs

# Fetch upstream TensorFold @ pinned commit and xgrammar @ v0.2.8 BEFORE surgical patches
ARG SM=121
ARG TF_REPO=https://github.com/ashhart/TensorFold.git
ARG TF_REF=83b5b7f186570f74066f31454b43f499d54a8628
ARG XGRAMMAR_TAG=v0.2.8
ARG XGRAMMAR_COMMIT=97787376faee5ed8466cfad57c99855e4ce2f6aa

RUN set -e; \
    TF_BASE="${TF_REPO%.git}"; \
    upstream_url="${TF_BASE}/archive/${TF_REF}.tar.gz"; \
    ok=0; \
    for prefix in ${ASSET_CACHE_URL:+__CACHE__} ${GH_MIRRORS} __UPSTREAM__; do \
      case "${prefix}" in \
        __CACHE__)    url="${ASSET_CACHE_URL%/}/TensorFold-${TF_REF}.tar.gz" ;; \
        __UPSTREAM__) url="${upstream_url}" ;; \
        *)            url="${prefix%/}/${upstream_url}" ;; \
      esac; \
      echo "TensorFold: trying ${url}"; \
      if curl --connect-timeout 15 --max-time 300 --retry 5 --retry-all-errors --retry-delay 3 -fsSL -o /tmp/tf.tar.gz "${url}" && \
         test "$(gzip -dc /tmp/tf.tar.gz | git get-tar-commit-id)" = "${TF_REF}"; then ok=1; break; fi; \
      rm -f /tmp/tf.tar.gz; \
    done; \
    [ "${ok}" = 1 ] || { echo "TensorFold ${TF_REF}: fetch failed" >&2; exit 1; }; \
    mkdir -p /tensorfold && tar -xzf /tmp/tf.tar.gz -C /tensorfold --strip-components=1 && \
    rm -f /tmp/tf.tar.gz && git init -q /tensorfold

RUN set -e; \
    fetch_gh_tar() { \
      repo="$1"; commit="$2"; dest="$3"; \
      upstream_url="https://codeload.github.com/${repo}/tar.gz/${commit}"; \
      cache_name="$(echo "${repo}" | tr '/' '-')-${commit}.tar.gz"; \
      ok=0; \
      for prefix in ${ASSET_CACHE_URL:+__CACHE__} ${GH_MIRRORS} __UPSTREAM__; do \
        case "${prefix}" in \
          __CACHE__)    url="${ASSET_CACHE_URL%/}/${cache_name}" ;; \
          __UPSTREAM__) url="${upstream_url}" ;; \
          *)            url="${prefix%/}/${upstream_url}" ;; \
        esac; \
        echo "gh_tar(${repo}): trying ${url}"; \
        if curl --connect-timeout 15 --max-time 120 --retry 5 --retry-all-errors --retry-delay 2 -fsSL -o /tmp/gh.tar.gz "${url}" && \
           test "$(gzip -dc /tmp/gh.tar.gz | git get-tar-commit-id)" = "${commit}"; then ok=1; break; fi; \
        rm -f /tmp/gh.tar.gz; \
      done; \
      [ "${ok}" = 1 ] || { echo "fetch_gh_tar failed for ${repo}@${commit}" >&2; return 1; }; \
      mkdir -p "${dest}" && tar -xzf /tmp/gh.tar.gz -C "${dest}" --strip-components=1 && \
      rm -f /tmp/gh.tar.gz; \
    }; \
    fetch_gh_tar "mlc-ai/xgrammar" "${XGRAMMAR_COMMIT}" /deps/xgrammar && \
    fetch_gh_tar "jeremy-rifkin/cpptrace" "6689d14c203eed390ae7bb64f56a983cfd7dff9c" /deps/xgrammar/3rdparty/cpptrace && \
    fetch_gh_tar "dmlc/dlpack" "bbd2f4d32427e548797929af08cfe2a9cbb3cf12" /deps/xgrammar/3rdparty/dlpack && \
    fetch_gh_tar "google/googletest" "df1544bcee0c7ce35cd5ea0b3eb8cc81855a4140" /deps/xgrammar/3rdparty/googletest && \
    git -C /deps/xgrammar init -q && \
    git -C /deps/xgrammar -c user.name=build -c user.email=build@local commit --allow-empty -q -m "${XGRAMMAR_TAG} (${XGRAMMAR_COMMIT})" && \
    git -C /deps/xgrammar tag "${XGRAMMAR_TAG}" && \
    test "$(git -C /deps/xgrammar describe --tags --exact-match)" = "${XGRAMMAR_TAG}"

# Apply pinned MiaAI upstream patches (103 patches: v1.4.2 0001..0093 @ e3eaf5b8 + 11 cherry-picks from v1.5.2 @ f8a36308, Apache-2.0)
COPY upstream/patches-upstream /opt/tf-patches-upstream
RUN cd /tensorfold && \
    count=0; \
    for p in /opt/tf-patches-upstream/*.patch; do \
      [ -e "$p" ] || continue; \
      echo "applying upstream $(basename "$p")"; \
      git apply --check "$p" && git apply "$p" || exit 1; \
      count=$((count + 1)); \
    done; \
    echo "Applied ${count} upstream patches" && test "${count}" -eq 103

# Apply TensorFold-Surgical patches 0094..0108 (15 patches, Apache-2.0)
COPY patches-surgical /opt/tf-patches-surgical
RUN cd /tensorfold && \
    count=0; \
    for p in /opt/tf-patches-surgical/*.patch; do \
      [ -e "$p" ] || continue; \
      echo "applying surgical $(basename "$p")"; \
      git apply --check "$p" && git apply "$p" || exit 1; \
      count=$((count + 1)); \
    done; \
    echo "Applied ${count} surgical patches" && test "${count}" -eq 15

# Apply selective TensorFold v1.4.7 Apache-2.0 ports (4 patches: security hardening, batch-invariance auditor, router_glue warp pairing, opt-in Engram fuse_dec)
COPY upstream/patches-upstream-147 /opt/tf-patches-147
RUN cd /tensorfold && \
    count=0; \
    for p in /opt/tf-patches-147/*.patch; do \
      [ -e "$p" ] || continue; \
      echo "applying 1.4.7 port $(basename "$p")"; \
      git apply --check "$p" && git apply "$p" || exit 1; \
      count=$((count + 1)); \
    done; \
    echo "Applied ${count} TensorFold 1.4.7 port patches" && test "${count}" -eq 4

# Apply V1.56 upstream ports (1 combined patch from v1.4.8/main: cone, wide 3840/4K prefill, split KV default, TP-sharded long-context indexer, top-position/fast-path and prefill-debt fixes)
COPY upstream/patches-v156 /opt/tf-patches-v156
RUN cd /tensorfold && \
    count=0; \
    for p in /opt/tf-patches-v156/*.patch; do \
      [ -e "$p" ] || continue; \
      echo "applying v1.56 port $(basename "$p")"; \
      git apply --check "$p" && git apply "$p" || exit 1; \
      count=$((count + 1)); \
    done; \
    echo "Applied ${count} TensorFold v1.56 port patches" && test "${count}" -eq 1

# Apply V1.57 upstream ports (1 combined patch ported from MiaAI v1.6.1 0119..0135: sessions forgetDamaged, piece GPU time accounting, whole replay cancel, 600s upload deadline, forced tool grammar schema normalization, tool_choice:none DSML strip, vision sidecar single-copy, server DSML orphan recovery, Anthropic system-reminder attach, CUDA graph capture retry/backoff, longpf window join)
COPY upstream/patches-v157 /opt/tf-patches-v157
RUN cd /tensorfold && \
    count=0; \
    for p in /opt/tf-patches-v157/*.patch; do \
      [ -e "$p" ] || continue; \
      echo "applying v1.57 port $(basename "$p")"; \
      git apply --check "$p" && git apply "$p" || exit 1; \
      count=$((count + 1)); \
    done; \
    echo "Applied ${count} TensorFold v1.57 port patches" && test "${count}" -eq 1

# Optional build-time zig unit tests (enable in S1/staging via --build-arg RUN_ZIG_TESTS=1)
ARG RUN_ZIG_TESTS=0
RUN if [ "${RUN_ZIG_TESTS}" = "1" ]; then \
      cd /tensorfold && /opt/zig/zig build test-dsv41-surgical test-dsv41-shared test-dsv41-sm-host test-dsv41-token-map test-dsv41-state test-batch-invariance-host -Doptimize=ReleaseFast -j"${BUILD_JOBS}"; \
    fi

# Build tp_mailbox.fatbin, libtfgrammar.so, dsv41-serve, dsv41-assets, and dsv41-engram-pack
RUN cd /tensorfold && \
    /usr/local/cuda/bin/nvcc -fatbin -O3 -std=c++17 -gencode=arch=compute_${SM},code=sm_${SM} \
      -o /opt/tensorfold/share/tp_mailbox.fatbin zig/src/fabric/tp/mailbox.cu && \
    /opt/zig/zig build grammar -Dxgrammar=/deps/xgrammar \
      -Doptimize=ReleaseFast --prefix /grammar -j"${BUILD_JOBS}" && \
    cp /grammar/native/lib/libtfgrammar.so /opt/tensorfold/lib/ && \
    /opt/zig/zig build dsv41-serve \
      -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc \
      -Dtp-fatbin=/opt/tensorfold/share/tp_mailbox.fatbin -Dsm=${SM} \
      -Doptimize=ReleaseFast --prefix /opt/tensorfold -j"${BUILD_JOBS}" && \
    /opt/zig/zig build dsv41-assets dsv41-engram-pack \
      -Doptimize=ReleaseFast --prefix /opt/tensorfold -j"${BUILD_JOBS}" && \
    test -x /opt/tensorfold/bin/tensorfold-dsv41 && \
    test -x /opt/tensorfold/bin/tf-dsv41 && \
    test -x /opt/tensorfold/bin/tf-dsv41-token-map && \
    test -x /opt/tensorfold/bin/tf-dsv41-assets && \
    test -x /opt/tensorfold/bin/tf-dsv41-engram-pack && \
    test -f /opt/tensorfold/share/tp_mailbox.fatbin && \
    test -f /opt/tensorfold/lib/libtfgrammar.so && \
    for f in LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES; do \
      if [ -e "/tensorfold/$f" ]; then cp -a "/tensorfold/$f" /opt/tensorfold/share/doc/tensorfold/ || exit 1; fi; done && \
    rm -rf /tensorfold /deps /grammar /root/.cache/zig

COPY upstream/tools/vision /opt/tensorfold/share/vision
COPY NOTICE /opt/tensorfold/share/doc/tensorfold/NOTICE.tensorfold-surgical

ARG IMAGE_HASH=v1.57
LABEL tf.hash=${IMAGE_HASH} tf.engine=zig-dsv41-surgical tf.repo=${TF_REPO} tf.ref=${TF_REF}
ENV PATH=/opt/tensorfold/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/tensorfold/lib:${LD_LIBRARY_PATH}
WORKDIR /workspace
