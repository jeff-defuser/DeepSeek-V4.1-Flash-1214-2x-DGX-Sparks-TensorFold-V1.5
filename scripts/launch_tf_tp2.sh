#!/usr/bin/env bash
# TensorFold-Surgical (dsv41-tensorfold-a) — Dual-Node TP=2 Launcher (asus + msi)
# Copyright 2026 Jeff (@jeff-defuser) and Contributors.
# Licensed under the Apache License, Version 2.0 (see ../NOTICE).
#
# Topology:
#   - Rank 0 Head:   asus (gx10-3896, CX7 10.1.1.10, Tailscale 100.73.4.119)
#                    container: dsv41-tf, API: http://100.73.4.119:18402/v1
#   - Rank 1 Worker: msi  (edgexpert-0b13, CX7 10.1.1.11, Tailscale 100.112.83.73)
#                    container: dsv41-tf (tf-dsv41 follow)
#   - Vision Sidecar: msi (VISION_ON_WORKER=1, 10.1.1.11:18950)
#                    container: dsv41-tf-vision (--memory=6g, lazy load + idle unload)
#
# Zero sudo, zero NFS, zero laptop-WiFi bulk traffic.
#
# Usage:
#   bash scripts/launch_tf_tp2.sh {start|stop|restart|status}
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

ASUS_HOST="${ASUS_HOST:-asus}"
MSI_HOST="${MSI_HOST:-msi}"
ASUS_CX7="${ASUS_CX7:-10.1.1.10}"
MSI_CX7="${MSI_CX7:-10.1.1.11}"
ASUS_TS="${ASUS_TS:-100.73.4.119}"

IMAGE="${IMAGE:-dsv41-tf-surgical:v1.57}"
CONTAINER="${CONTAINER:-dsv41-tf}"
VISION_CONTAINER="${VISION_CONTAINER:-dsv41-tf-vision}"

API_HOST="${API_HOST:-0.0.0.0}"
API_PORT="${API_PORT:-18402}"
SERVED_NAME="${SERVED_NAME:-DeepSeek-V4.1-Flash-1214}"
MASTER_PORT="${MASTER_PORT:-29572}"

CONTEXT="${CONTEXT:-524288}"
POOL_TOKENS="${POOL_TOKENS:-2097152}"
PARALLEL="${PARALLEL:-4}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
THINKING="${THINKING:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
DRAFTS="${DRAFTS:-1}"
EXPERT_TOPP="${EXPERT_TOPP:-}"
TOPK="${TOPK:-}"
# MiaAI v1.4.2 (0077..0093) golden-v2 runtime defaults (set empty to disable for :golden-s4 rollback)
PREFILL_PIECES="${PREFILL_PIECES:-1}"
PREFILL_DECODE_ROWS="${PREFILL_DECODE_ROWS:-512}"
PREFILL_SHARE="${PREFILL_SHARE:-0.3}"
SSE_PACE="${SSE_PACE:-1}"
SESSION_MARKS="${SESSION_MARKS:-1}"
# V3-2/V3-3 golden-v2 head/drafter/depth defaults
DSPARK_INT4_HEAD="${DSPARK_INT4_HEAD:-1}"
CERT_HEAD="${CERT_HEAD:-1}"
CERT_HEAD_SAMP="${CERT_HEAD_SAMP:-1}"
CONF_FEAT="${CONF_FEAT:-/assets/conf_feat_v33.txt}"
# V3-4 Plan B runtime rank-2 refusal-subspace abliteration (default OFF=0 for stock 0-ULP fidelity; set ABLIT_SCALE=1.0 default (V1.56))
ABLIT_PATH="${ABLIT_PATH:-/assets/ablit_piecrust_1214.bin}"
ABLIT_SCALE="${ABLIT_SCALE:-1.0}"
# V1.54 Phase 1 zero-rebuild memory reclaim defaults (opt-out with 0 / empty)
ENGINE_NCCL_TRIM="${ENGINE_NCCL_TRIM:-1}"
ENGINE_MALLOC_TUNING="${ENGINE_MALLOC_TUNING:-1}"
ARENA="${ARENA:-pack}"
EX_STACKS="${EX_STACKS:-1}"
STREAM_LAZY="${STREAM_LAZY:-1}"
# V1.55 opt-in native CUDA Engram _fuse_dec epilogue (default OFF=0 for Triton _fuse_dec parity)
CUDA_FUSE_DEC="${CUDA_FUSE_DEC:-1}"

CPUSET="${CPUSET:-5-9,15-19}"
ROCE_HCAS="${ROCE_HCAS:-rocep1s0f1,roceP2p1s0f1}"
ROCE_IFNAME="${ROCE_IFNAME:-enp1s0f1np1}"
ROCE_GID_INDEX="${ROCE_GID_INDEX:-3}"

VISION="${VISION:-1}"
VISION_PORT="${VISION_PORT:-18950}"
VISION_ADDR="${VISION_ADDR:-${MSI_CX7}:${VISION_PORT}}"
# Preload CUDA context before rank 1 fills UMA (avoids NVRM kgrctxAllocMainCtxBuffer OOM under fragmentation).
# Keep idle_unload=30 so PyTorch retains the CUDA primary context while unloading the ~926 MiB ViT weights when idle.
VISION_PRELOAD="${VISION_PRELOAD:-1}"
VISION_IDLE_UNLOAD_S="${VISION_IDLE_UNLOAD_S:-30}"
VISION_EMBED_CACHE_MB="${VISION_EMBED_CACHE_MB:-256}"
VISION_ADAPTIVE_TOKENS="${VISION_ADAPTIVE_TOKENS:-1}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-50}"
VISION_MAX_ROWS="${VISION_MAX_ROWS:-40000}"

WAIT_TIMEOUT="${WAIT_TIMEOUT:-600}"
STOP_TIMEOUT="${STOP_TIMEOUT:-25}"

MODEL_STUB_DIR="${MODEL_STUB_DIR:-/home/jeff/models/dsv41-tf-stagec-model-stub}"
VISION_MODEL_MSI="${VISION_MODEL_MSI:-/home/jeff/models/dsv41-tf-vision-only}"
ASSETS_DIR="${ASSETS_DIR:-/home/jeff/models/dsv41-tf-assets}"
ENGRAM_R0_DIR="${ENGRAM_R0_DIR:-/home/jeff/models/dsv41-tf-engram-r0}"
ENGRAM_R1_DIR="${ENGRAM_R1_DIR:-/home/jeff/models/dsv41-tf-engram-r1}"
PREPARED_R0_DIR="${PREPARED_R0_DIR:-/home/jeff/models/dsv41-tf-stagec-prepared-r0}"
PREPARED_R1_DIR="${PREPARED_R1_DIR:-/home/jeff/models/dsv41-tf-stagec-prepared-r1}"

STATE_SUBDIR=".local/state/dsv41-tf-surgical"
CACHE_SUBDIR=".cache/dsv41-tf-surgical"

log() { printf '[launch_tf_tp2] %s\n' "$*"; }
die() { printf '[launch_tf_tp2] ERROR: %s\n' "$*" >&2; exit 1; }

ssh_asus() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$ASUS_HOST" "$@"; }
ssh_msi()  { ssh -o BatchMode=yes -o ConnectTimeout=10 "$MSI_HOST"  "$@"; }

build_engine_env() {
  local -n _arr=$1
  _arr=(
    "TF_EXPERIMENTAL=deepseek"
    "TF_TP_WORLD=2"
    "TF_TP_MASTER=${ASUS_CX7}"
    "TF_TP_PORT=${MASTER_PORT}"
    "TF_TP_DEVICE=0"
    "TF_COMM_BACKEND=roce"
    "TF_TP_ROCE_FAST=1"
    "TF_TP_ROCE_FALLBACK=error"
    "TF_TP_ROCE_HCA=${ROCE_HCAS}"
    "TF_TP_ROCE_POLLERS=1"
    "TF_TP_ROCE_STAGGER_NS=150"
    "TF_ROCE_GID_INDEX=${ROCE_GID_INDEX}"
    "TF_TP_MAILBOX_MAX_KB=1024"
    "TF_TP_PLAN_LINK=rdma"
    "TF_TP_PLAN_PIN=auto"
    "TF_TP_PLAN_TIMEOUT=1800"
    "TF_TP_KERNEL_IMAGE=/opt/tensorfold/share/tp_mailbox.fatbin"
    "TF_RANK_SECRET_FILE=/run/secrets/rank-secret"
    "TF_DSV41_ASSETS=/assets"
    "TF_DSV41_ENGRAM_DIR=/engram"
    "TF_DSV41_PREPARED=/prepared"
    "TF_DSV41_PREPARED_ONLY=1"
    "TF_DSV41_PREPARED_WRITE=0"
    "TF_DSV41_PREPARED_VERIFY=${PREPARED_VERIFY:-1}"
    "TF_DSV41_CONTEXT=${CONTEXT}"
    "TF_DSV41_POOL_TOKENS=${POOL_TOKENS}"
    "TF_DSV41_SLOTS=${PARALLEL}"
    "TF_DSV41_DRAFTS=${DRAFTS}"
    "TF_DSV41_SLOT_DRAFTS=${DRAFTS}"
    "TF_DSV41_SPEC_DRAFT=${DRAFTS}"
    "TF_DSV41_DRAFT_GRAPHS=${DRAFTS}"
    "TF_DSV41_GRAPHS=1"
    "TF_DSV41_R1=1"
    "TF_DSV41_OWN_PREFILL=1"
    "TF_DSV41_SAMPLING=1"
    "TF_DSV41_KV_SPLIT=1"
    "TF_DSV41_KV_SPLIT_COMPACT=1"
    "TF_DSV41_KV_SPLIT_DEDUP=1"
    "TF_DSV41_KV_SPLIT_EARLY=1"
    "TF_DSV41_KV_SPLIT_HISTORY=1"
    "TF_DSV41_FORMS_INPLACE=1"
    "TF_DSV41_FLOAT_LINEAR=0"
    "TF_DSV41_IMAGES=native"
    "TF_DSV41_BIAS_VL=1"
    "TF_DSV41_GRAMMAR=1"
    "TENSORFOLD_TOOL_GRAMMAR=0"
    "TF_DSV41_SESSIONS=1"
    "TF_DSV41_SESSION_SLOTS=1"
    "TF_DSV41_SESSION_RAM_MIB=512"
    "TF_DSV41_SESSION_DISK=/sessions"
    "TF_DSV41_SESSION_DISK_GIB=32"
    "TF_DSV41_SESSION_DISK_MIN=1024"
    "TF_DSV41_ENGRAM_GATE=1"
    "TF_DSV41_ENGRAM_WARM=1"
    "TF_DSV41_ENGRAM_REAP_BATCH=1"
    "TF_DSV41_ENGRAM_CACHE=524288"
    "TF_DSV41_ENGRAM_WKV_SHARD=1"
    "TF_DSV41_ENGRAM_KEEPALIVE_MS=25"
    "TF_DSV41_L2PF=1"
    "TF_DSV41_L2PF_MB=12"
    "TF_DSV41_L2PF_O_MB=16"
    "TF_DSV41_L2PF_F_MB=11"
    "TF_DSV41_L2PF_X_MB=16"
    "TF_DSV41_L2PF_HEAD_MB=16"
    "TF_DSV41_L2PF_PACE_GBPS=150"
    "TF_DSV41_L2PF_F2=1"
    "TF_DSV41_L2PF_ENGRAM_LATE=1"
    "TF_DSV41_PREFETCH_AHEAD=1"
    "TF_DSV41_PREFILL=replay"
    "TF_DSV41_PF_DENSE=fused"
    "TF_DSV41_PF_DENSE_FP8=1"
    "TF_DSV41_GM_V2=1"
    "TF_DSV41_GM_V3=1"
    "TF_DSV41_PF_OVERLAP=0"
    "TF_DSV41_PF_OVERLAP_SITE=0"
    "TF_DSV41_INDEX_BUDGET_MIB=64"
    "TF_DSV41_INDEX_BOUND=1"
    "TF_DSV41_SHORT_IDX_SKIP=1"
    "TF_DSV41_STREAM_RB=2"
    "TF_DSV41_KV_NORM_STORE=1"
    "TF_DSV41_KV_SKIP_CLEAN_SYNC=1"
    "TF_DSV41_ROUTER_GROUP_ROT=1"
    "TF_DSV41_X3LD_EPI=1"
    "TF_DSV41_ATTN_SPLIT_P2=1"
    "TF_DSV41_DENSE_GB10=1"
    "TF_DSV41_MHC_SITE_ROWS=512"
    "TF_DSV41_MHC_PFDEC=0"
    "TF_DSV41_MHC_DEFER=1"
    "TF_DSV41_MHC_PROJ_DEFER=14"
    "TF_DSV41_MHC_PROJ_MIN_ROWS=6"
    "TF_DSV41_COEF_LATE=0"
    "TF_DSV41_LIN2=1"
    "TF_DSV41_LIN2_CLUSTER=0"
    "TF_DSV41_ROUND_GRAPH=1"
    "TF_DSV41_CALIB=zig"
    "TF_DSV41_CALIB_DIR=/cache/calib"
    "TF_DSV41_SAMPLED_CAL=1"
    "TF_DSV41_SAMP_BATCH=1"
    "TF_DSV41_DRAFT_BATCH_PROJ=1"
    "TF_DSV41_DRAFT_CHAIN=1"
    "TF_DSV41_DRAFT_CHAIN_CUDA=1"
    "TF_DSV41_DRAFT_OVERLAP=1"
    "TF_DSV41_DRAFT_CAPTURE=1"
    "TF_DSV41_MARGIN_CAL=1"
    "TF_DSV41_NUCLEUS=64"
    "TF_DSV41_SPEC_NUCLEUS=1"
    "TF_DSV41_ADAPT_BYPASS=4"
    "TF_DSV41_DRAFT_TEMP_ADAPT=0"
    "TF_DSV41_HYBRID_SPARK=0"
    "TF_DSV41_DSPARK_WIDTH=5"
    "TF_DSV41_DSPARK_NARROW=3"
    "TF_DSV41_DSPARK_W2=0"
    "TF_DSV41_DS_L2PF_MASK=15"
    "TF_DSV41_DS_DRAFT_NUC=1"
    "TF_DSV41_DS_COMPACT=1"
    "TF_DSV41_DS_NUC_GAMMA=0.5"
    "TF_DSV41_MARKOV_FULL=2"
    "TF_DSV41_MARKOV_FP8=1"
    "TF_DSV41_EMC=0"
    "TF_DSV41_BUCKET_VERIFY=1"
    "TF_DSV41_COPY_DRAFTER=1"
    "TF_DSV41_COPY_FIRST=1"
    "TF_DSV41_LOOKUP=1"
    "TF_DSV41_LOOKUP_MIN=4"
    "TF_DSV41_PREDICTION=1"
    "TF_DSV41_PREDICTION_MAX=65536"
    "TF_DSV41_DEPTH_JOINT=2"
    "TF_DSV41_DEPTH_HOST_MS=0.5"
    "TF_DSV41_DEPTH_FAIR=0.0"
    "TF_DSV41_ROWS_CAP=64"
    "TF_DSV41_BRANCHES=1"
    "TF_DSV41_BRANCHES_PRIO=side"
    "TF_DSV41_GREEDY_GPU=1"
    "TF_DSV41_SCHEMA_PROMPT=1"
    "TF_DSV41_FLOOR_GIB=2.0"
    "TF_DSV41_FLOOR_HARD_GIB=1.5"
    "TF_DSV41_PF_WS_FLOOR_GIB=2.0"
    "TF_DSV41_SERVE_DIP_GIB=2.0"
    "TF_DSV41_STALL_EXIT_S=300"
    "TF_DRAIN_S=20"
    "TF_SSE_KEEPALIVE_S=15"
    "NCCL_SOCKET_IFNAME=${ROCE_IFNAME}"
    "NCCL_IB_HCA=${ROCE_HCAS}"
    "NCCL_IB_GID_INDEX=${ROCE_GID_INDEX}"
    "NCCL_CUMEM_ENABLE=0"
    "NCCL_CUMEM_HOST_ENABLE=0"
    "LD_LIBRARY_PATH=/opt/tensorfold/lib:/usr/local/lib/python3.14/dist-packages/nvidia/nccl/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64"
    "HF_HUB_OFFLINE=1"
  )
  # EXPERT_TOPP defaults to empty (1.0 = unpruned, zero expert dropping); Option C allows EXPERT_TOPP=0.95.
  if [[ -n "$EXPERT_TOPP" ]]; then
    _arr+=("TF_DSV41_EXPERT_TOPP=${EXPERT_TOPP}")
  fi
  if [[ -n "$TOPK" ]]; then
    _arr+=("TF_DSV41_TOPK=${TOPK}")
  fi
  if [[ -n "$PREFILL_PIECES" ]]; then
    _arr+=("TF_DSV41_PREFILL_PIECES=${PREFILL_PIECES}")
  fi
  if [[ -n "$PREFILL_DECODE_ROWS" ]]; then
    _arr+=("TF_DSV41_PREFILL_DECODE_ROWS=${PREFILL_DECODE_ROWS}")
  fi
  if [[ -n "$PREFILL_SHARE" ]]; then
    _arr+=("TF_DSV41_PREFILL_SHARE=${PREFILL_SHARE}")
  fi
  if [[ -n "$SSE_PACE" ]]; then
    _arr+=("TF_SSE_PACE=${SSE_PACE}")
  fi
  if [[ -n "$SESSION_MARKS" ]]; then
    _arr+=("TF_DSV41_SESSION_MARKS=${SESSION_MARKS}")
  fi
  if [[ -n "$DSPARK_INT4_HEAD" ]]; then
    _arr+=("TF_DSV41_DSPARK_INT4_HEAD=${DSPARK_INT4_HEAD}")
  fi
  if [[ -n "$CERT_HEAD" ]]; then
    _arr+=("TF_DSV41_CERT_HEAD=${CERT_HEAD}")
  fi
  if [[ -n "$CERT_HEAD_SAMP" ]]; then
    _arr+=("TF_DSV41_CERT_HEAD_SAMP=${CERT_HEAD_SAMP}")
  fi
  if [[ -n "$CONF_FEAT" ]]; then
    _arr+=("TF_DSV41_CONF_FEAT=${CONF_FEAT}")
  fi
  if [[ -n "$ABLIT_PATH" ]]; then
    _arr+=("TF_DSV41_ABLIT_PATH=${ABLIT_PATH}")
  fi
  if [[ -n "$ABLIT_SCALE" ]]; then
    _arr+=("TF_DSV41_ABLIT_SCALE=${ABLIT_SCALE}")
  fi
  if [[ "$ENGINE_NCCL_TRIM" == "1" ]]; then
    _arr+=(
      "NCCL_MAX_NCHANNELS=4"
      "NCCL_BUFFSIZE=2097152"
      "NCCL_PROTO=Simple"
    )
  fi
  if [[ "$ENGINE_MALLOC_TUNING" == "1" ]]; then
    _arr+=(
      "MALLOC_ARENA_MAX=2"
      "MALLOC_MMAP_THRESHOLD_=131072"
      "MALLOC_TRIM_THRESHOLD_=131072"
    )
  fi
  if [[ -n "$ARENA" ]]; then
    _arr+=("TF_DSV41_ARENA=${ARENA}")
  fi
  if [[ -n "$EX_STACKS" ]]; then
    _arr+=("TF_DSV41_EX_STACKS=${EX_STACKS}")
  fi
  if [[ -n "$STREAM_LAZY" ]]; then
    _arr+=("TF_DSV41_STREAM_LAZY=${STREAM_LAZY}")
  fi
  if [[ "$CUDA_FUSE_DEC" == "1" ]]; then
    _arr+=("TF_DSV41_CUDA_FUSE_DEC=${CUDA_FUSE_DEC}")
  fi
  if [[ "$VISION" == "1" ]]; then
    _arr+=(
      "TF_DSV41_VISION_ADDR=${VISION_ADDR}"
      "TF_DSV41_VISION_ADAPTIVE_TOKENS=${VISION_ADAPTIVE_TOKENS}"
      "TF_DSV41_VISION_MAX_IMAGES=${VISION_MAX_IMAGES}"
      "TF_DSV41_VISION_MAX_ROWS=${VISION_MAX_ROWS}"
    )
  fi
}

ensure_secrets_and_dirs() {
  log "Ensuring state/cache directories, seccomp profile, vision tools, and shared rank secret"
  ssh_asus "mkdir -p \$HOME/${STATE_SUBDIR} \$HOME/${CACHE_SUBDIR}/sessions-r0 \$HOME/${CACHE_SUBDIR}/cache-r0 && chmod 700 \$HOME/${STATE_SUBDIR}"
  ssh_msi  "mkdir -p \$HOME/${STATE_SUBDIR} \$HOME/${CACHE_SUBDIR}/sessions-r1 \$HOME/${CACHE_SUBDIR}/cache-r1 \$HOME/${CACHE_SUBDIR}/vision && chmod 700 \$HOME/${STATE_SUBDIR}"

  local seccomp_src="${PROJECT_DIR}/upstream/scripts/seccomp-io-uring.json"
  [[ -s "$seccomp_src" ]] || die "Missing $seccomp_src"
  scp -q "$seccomp_src" "${ASUS_HOST}:${STATE_SUBDIR}/seccomp-io-uring.json"
  scp -q "$seccomp_src" "${MSI_HOST}:${STATE_SUBDIR}/seccomp-io-uring.json"

  local vision_src="${PROJECT_DIR}/upstream/tools/vision"
  [[ -f "$vision_src/vision_encoder.py" ]] || die "Missing $vision_src/vision_encoder.py"
  tar -C "$vision_src" -cf - . | ssh_msi "tar -C \$HOME/${CACHE_SUBDIR}/vision -xf -"

  # Generate shared 32-byte base64 rank secret if missing on asus, and mirror to msi via stdin (mode 600, never in CLI args)
  ssh_asus "if [[ ! -s \$HOME/${STATE_SUBDIR}/rank-secret ]]; then (umask 077; head -c 32 /dev/urandom | base64 > \$HOME/${STATE_SUBDIR}/rank-secret); fi; chmod 600 \$HOME/${STATE_SUBDIR}/rank-secret"
  ssh_asus "cat \$HOME/${STATE_SUBDIR}/rank-secret" | \
    ssh_msi "umask 077; cat > \$HOME/${STATE_SUBDIR}/rank-secret && chmod 600 \$HOME/${STATE_SUBDIR}/rank-secret"
}

stop_all() {
  log "Stopping ${CONTAINER} on ${ASUS_HOST} and ${MSI_HOST}, plus ${VISION_CONTAINER} on ${MSI_HOST}"
  ssh_asus "docker stop -t ${STOP_TIMEOUT} ${CONTAINER} 2>/dev/null || true; docker rm -f ${CONTAINER} 2>/dev/null || true"
  ssh_msi  "docker stop -t ${STOP_TIMEOUT} ${CONTAINER} ${VISION_CONTAINER} 2>/dev/null || true; docker rm -f ${CONTAINER} ${VISION_CONTAINER} 2>/dev/null || true"
}

show_status() {
  echo "=== ${ASUS_HOST} (Rank 0 Head) ==="
  ssh_asus "docker ps -a --filter 'name=^/${CONTAINER}$' --format '{{.Names}}\t{{.Image}}\t{{.Status}}'; awk '/MemAvailable|SwapTotal|SwapFree/ {print}' /proc/meminfo"
  echo "=== ${MSI_HOST} (Rank 1 Worker + Vision) ==="
  ssh_msi  "docker ps -a --filter 'name=^/${CONTAINER}' --format '{{.Names}}\t{{.Image}}\t{{.Status}}'; awk '/MemAvailable|SwapTotal|SwapFree/ {print}' /proc/meminfo"
  echo "=== API Probe (http://${ASUS_TS}:${API_PORT}/health) ==="
  curl -sf --max-time 5 "http://${ASUS_TS}:${API_PORT}/health" || echo "(not responding)"
  echo
}

start_all() {
  stop_all
  ensure_secrets_and_dirs

  # Verify identical image digest or exact engine binary SHA-256 parity on both nodes
  local img_asus img_msi
  img_asus="$(ssh_asus "docker image inspect --format '{{.Id}}' '${IMAGE}'")" || die "Image ${IMAGE} missing on ${ASUS_HOST}"
  img_msi="$(ssh_msi   "docker image inspect --format '{{.Id}}' '${IMAGE}'")" || die "Image ${IMAGE} missing on ${MSI_HOST}"
  if [[ "$img_asus" == "$img_msi" ]]; then
    log "Verified identical image digest on both Sparks: ${img_asus}"
  else
    local sha_asus sha_msi
    sha_asus="$(ssh_asus "docker run --rm --entrypoint sh '${IMAGE}' -c 'sha256sum /opt/tensorfold/bin/tensorfold-dsv41 /opt/tensorfold/bin/tf-dsv41'")"
    sha_msi="$(ssh_msi   "docker run --rm --entrypoint sh '${IMAGE}' -c 'sha256sum /opt/tensorfold/bin/tensorfold-dsv41 /opt/tensorfold/bin/tf-dsv41'")"
    [[ "$sha_asus" == "$sha_msi" ]] || die "Binary SHA-256 mismatch between ${ASUS_HOST} and ${MSI_HOST} for ${IMAGE}"
    log "Verified identical engine binary SHA-256 on both Sparks (image IDs differ due to per-node build timestamps)"
  fi

  # Evict prepared layer images from page cache before boot so neither Spark triggers kswapd
  log "Evicting prepared layer page cache (POSIX_FADV_DONTNEED) on ${ASUS_HOST} and ${MSI_HOST}"
  local evict_py="import os, pathlib
for d in ('${PREPARED_R0_DIR}', '${PREPARED_R1_DIR}', '${VISION_MODEL_MSI}'):
    p = pathlib.Path(d)
    if not p.is_dir(): continue
    for f in p.rglob('*'):
        if f.is_file():
            try:
                fd = os.open(str(f), os.O_RDONLY)
                try: os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally: os.close(fd)
            except OSError: pass"
  ssh_asus "python3 -c $(printf '%q' "$evict_py")"
  ssh_msi  "python3 -c $(printf '%q' "$evict_py")"

  # Start vision sidecar on msi (Rank 1 worker) if enabled
  if [[ "$VISION" == "1" ]]; then
    log "Starting ${VISION_CONTAINER} on ${MSI_HOST} (${VISION_ADDR}, VISION_PRELOAD=${VISION_PRELOAD}, idle_unload=${VISION_IDLE_UNLOAD_S}s)"
    ssh_msi "docker run -d --rm --name '${VISION_CONTAINER}' \
      --init --gpus all --network host --memory=6g --memory-swap=6g \
      --log-driver json-file --log-opt max-size=50m --log-opt max-file=2 \
      -e 'VISION_PRELOAD=${VISION_PRELOAD}' \
      -e 'VISION_EMBED_CACHE_MB=${VISION_EMBED_CACHE_MB}' \
      -e 'VISION_ADAPTIVE_TOKENS=${VISION_ADAPTIVE_TOKENS}' \
      -v '${VISION_MODEL_MSI}:/model:ro' \
      -v \"\$HOME/${CACHE_SUBDIR}/vision:/vision:ro\" \
      --entrypoint python3 \
      '${IMAGE}' /vision/vision_encoder.py \
        --model /model --host '${MSI_CX7}' --port '${VISION_PORT}' \
        --max-images '${VISION_MAX_IMAGES}' --max-rows '${VISION_MAX_ROWS}' \
        $([[ "${VISION_ADAPTIVE_TOKENS}" == "1" ]] && echo '--adaptive-tokens') \
        --idle-unload-s '${VISION_IDLE_UNLOAD_S}' >/dev/null"

    local waited=0
    while ! ssh_msi "ss -ltn 'sport = :${VISION_PORT}' 2>/dev/null | grep -q LISTEN"; do
      (( waited < 120 )) || die "${VISION_CONTAINER} failed to listen on ${VISION_ADDR}"
      sleep 1
      waited=$((waited + 1))
    done
    log "${VISION_CONTAINER} listening on ${VISION_ADDR} (${waited}s)"
  fi

  local -a ENGINE_ENV=()
  build_engine_env ENGINE_ENV

  local env_flags=""
  local kv
  for kv in "${ENGINE_ENV[@]}"; do
    env_flags+="-e $(printf '%q' "$kv") "
  done

  local common_docker_args="--rm --init --gpus all --ipc=host --network host \
    --memory=118g --memory-swap=118g \
    --cpuset-cpus=${CPUSET} \
    --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=65536:524288 \
    --cap-add IPC_LOCK --device /dev/infiniband \
    --log-driver json-file --log-opt max-size=100m --log-opt max-file=3"

  # Launch Rank 1 Worker on msi first
  log "Starting Rank 1 Worker (${CONTAINER}) on ${MSI_HOST}: tf-dsv41 follow /model /assets"
  ssh_msi "docker run -d --name '${CONTAINER}' ${common_docker_args} \
    --security-opt seccomp=\$HOME/${STATE_SUBDIR}/seccomp-io-uring.json \
    -v '${MODEL_STUB_DIR}:/model:ro' \
    -v '${ENGRAM_R1_DIR}:/engram:ro' \
    -v '${ASSETS_DIR}:/assets:ro' \
    -v '${PREPARED_R1_DIR}:/prepared:ro' \
    -v \"\$HOME/${STATE_SUBDIR}/rank-secret:/run/secrets/rank-secret:ro\" \
    -v \"\$HOME/${CACHE_SUBDIR}/sessions-r1:/sessions\" \
    -v \"\$HOME/${CACHE_SUBDIR}/cache-r1:/cache\" \
    ${env_flags} -e TF_TP_RANK=1 \
    '${IMAGE}' tf-dsv41 follow /model /assets >/dev/null"

  # Launch Rank 0 Head on asus
  local serve_cmd="tensorfold-dsv41 serve /model --host ${API_HOST} --port ${API_PORT} --name ${SERVED_NAME} --context ${CONTEXT} --parallel ${PARALLEL} --max-tokens ${MAX_TOKENS} --reasoning-effort ${REASONING_EFFORT}"
  local api_key_mount=""
  if [[ "${API_KEY_AUTH:-1}" != "0" ]]; then
    api_key_mount="-v \"\$HOME/${STATE_SUBDIR}/api-key:/run/secrets/api-key:ro\""
    serve_cmd+=" --api-key-file /run/secrets/api-key"
  fi
  [[ "$THINKING" != "0" ]] || serve_cmd+=" --no-thinking"
  [[ "$DRAFTS" != "0" ]]   || serve_cmd+=" --no-drafts"

  log "Starting Rank 0 Head (${CONTAINER}) on ${ASUS_HOST}: ${serve_cmd}"
  ssh_asus "docker run -d --name '${CONTAINER}' ${common_docker_args} \
    --security-opt seccomp=\$HOME/${STATE_SUBDIR}/seccomp-io-uring.json \
    -v '${MODEL_STUB_DIR}:/model:ro' \
    -v '${ENGRAM_R0_DIR}:/engram:ro' \
    -v '${ASSETS_DIR}:/assets:ro' \
    -v '${PREPARED_R0_DIR}:/prepared:ro' \
    -v \"\$HOME/${STATE_SUBDIR}/rank-secret:/run/secrets/rank-secret:ro\" \
    ${api_key_mount} \
    -v \"\$HOME/${CACHE_SUBDIR}/sessions-r0:/sessions\" \
    -v \"\$HOME/${CACHE_SUBDIR}/cache-r0:/cache\" \
    ${env_flags} -e TF_TP_RANK=0 \
    '${IMAGE}' ${serve_cmd} >/dev/null"

  local t0
  t0="$(date +%s)"
  log "Waiting for http://${ASUS_TS}:${API_PORT}/health (timeout ${WAIT_TIMEOUT}s)..."
  while true; do
    if curl -sf --max-time 3 "http://${ASUS_TS}:${API_PORT}/health" >/dev/null 2>&1; then
      local elapsed=$(( $(date +%s) - t0 ))
      log "READY: http://${ASUS_TS}:${API_PORT}/health answered 200 OK in ${elapsed}s"
      break
    fi
    local r0_up r1_up
    r0_up="$(ssh_asus "docker inspect -f '{{.State.Running}}' '${CONTAINER}' 2>/dev/null || echo false")"
    r1_up="$(ssh_msi  "docker inspect -f '{{.State.Running}}' '${CONTAINER}' 2>/dev/null || echo false")"
    if [[ "$r0_up" != "true" || "$r1_up" != "true" ]]; then
      echo "=== ${ASUS_HOST} (${CONTAINER}) tail ===" >&2
      ssh_asus "docker logs --tail 40 '${CONTAINER}' 2>&1 || true" >&2
      echo "=== ${MSI_HOST} (${CONTAINER}) tail ===" >&2
      ssh_msi  "docker logs --tail 40 '${CONTAINER}' 2>&1 || true" >&2
      die "Container exited during boot (asus=${r0_up}, msi=${r1_up})"
    fi
    local elapsed=$(( $(date +%s) - t0 ))
    (( elapsed < WAIT_TIMEOUT )) || die "Timed out after ${WAIT_TIMEOUT}s waiting for API"
    sleep 2
  done
}

case "${1:-}" in
  start)   start_all ;;
  stop)    stop_all ;;
  restart) start_all ;;
  status)  show_status ;;
  *)
    echo "Usage: $0 {start|stop|restart|status}" >&2
    exit 2
    ;;
esac
