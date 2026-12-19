#!/usr/bin/env bash
# TensorFold-Surgical (`dsv41-tensorfold-a`) — Milestone S0 Foundry Build, Splice & Engram Pack (msi ONLY)
# Copyright 2026 Jeff (@jeff-defuser) and Contributors.
# Licensed under the Apache License, Version 2.0 (Clean-Room).
set -euo pipefail

IMAGE="${IMAGE:-dsv41-tf-surgical:s0-base}"
WORK_DIR="${WORK_DIR:-/home/jeff/dsv41-tensorfold-a}"
RAW_1214="${RAW_1214:-/home/jeff/models/dsv41-raw/deepseek_1214}"
RAW_DIFFBOT="${RAW_DIFFBOT:-/home/jeff/models/dsv41-raw/diffbot_exl3_3bpw}"
HOT_CACHE="${HOT_CACHE:-/home/jeff/models/dsv41-raw/hot_mxfp4_cache}"
STAGE_B_R0="${STAGE_B_R0:-/home/jeff/models/dsv41-stage-b-rank0}"
STAGE_B_R1="${STAGE_B_R1:-/home/jeff/models/dsv41-stage-b-rank1}"
OUT_MODEL="${OUT_MODEL:-/home/jeff/models/dsv41-tf-surgical}"
OUT_ENGRAM_R0="${OUT_ENGRAM_R0:-/home/jeff/models/dsv41-tf-engram-r0}"
OUT_ENGRAM_R1="${OUT_ENGRAM_R1:-/home/jeff/models/dsv41-tf-engram-r1}"
BUILD_JOBS="${BUILD_JOBS:-2}"

drop_cache_file() {
  python3 - "$1" <<'PY'
import os, sys
p = sys.argv[1]
if os.path.isfile(p):
    fd = os.open(p, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
PY
}

echo "[s0] Step 1/3: Building ${IMAGE} (BUILD_JOBS=${BUILD_JOBS}, sm_121a)"
cd "${WORK_DIR}"
docker build -f upstream/Dockerfile -t "${IMAGE}" \
  --build-arg TF_REF=83b5b7f186570f74066f31454b43f499d54a8628 \
  --build-arg BUILD_JOBS="${BUILD_JOBS}" \
  --build-arg IMAGE_HASH=s0-base .

echo "[s0] Step 2/3: Zero-download hybrid pack splice -> ${OUT_MODEL} (--network none)"
mkdir -p "${OUT_MODEL}" "${WORK_DIR}/receipts/s0"
docker run --rm --gpus all --network none --user "$(id -u):$(id -g)" \
  -v /home/jeff/models:/home/jeff/models \
  -v "${WORK_DIR}:/work" \
  "${IMAGE}" python3 /work/splice/build_tf_surgical_pack.py \
    --raw-1214 "${RAW_1214}" \
    --raw-diffbot "${RAW_DIFFBOT}" \
    --hot-cache "${HOT_CACHE}" \
    --stage-b-config "${STAGE_B_R0}/config.json" \
    --plan-receipt /work/stage_b_waterfill_plan_receipt.json \
    --stage-b-rank0 "${STAGE_B_R0}" \
    --stage-b-rank1 "${STAGE_B_R1}" \
    --viterbi-cu /work/kernels/viterbi_mul1_2b_sm121.cu \
    --output-dir "${OUT_MODEL}" \
    --viterbi-state-bits 10 \
    --viterbi-warmup 8 \
    --viterbi-blocks 288 \
    --receipt /work/receipts/s0/s0_splice_manifest.json

echo "[s0] Step 3/3: Zero-download Engram pack r0 & r1 (--network none)"
mkdir -p "${OUT_ENGRAM_R0}" "${OUT_ENGRAM_R1}"
for rank in 0 1; do
  out_dir="${OUT_ENGRAM_R0}"
  [[ "${rank}" == "1" ]] && out_dir="${OUT_ENGRAM_R1}"
  echo "[s0] Packing Engram rank ${rank}/2 -> ${out_dir}"
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v "${RAW_1214}:/in:ro" \
    -v "${out_dir}:/out" \
    "${IMAGE}" tf-dsv41-engram-pack pack /in /out --rank "${rank}" --world 2
  drop_cache_file "${RAW_1214}/model-00047-of-00048.safetensors"
  drop_cache_file "${RAW_1214}/model-00048-of-00048.safetensors"
  drop_cache_file "${out_dir}/engram-l1-r${rank}of2.bin"
  drop_cache_file "${out_dir}/engram-l14-r${rank}of2.bin"
  echo "[s0] Verifying Engram rank ${rank}/2"
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v "${RAW_1214}:/in:ro" \
    -v "${out_dir}:/out:ro" \
    "${IMAGE}" tf-dsv41-engram-pack verify /in /out --rank "${rank}" --world 2 --samples 2048
done
echo "[s0] Foundry build, splice & Engram pack COMPLETE."
