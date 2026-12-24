#!/usr/bin/env python3
"""TensorFold-Surgical V2 paired A/B workload harness (Phase 0).

Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (clean-room).

Modes:
  exactness     7-prompt SHA-256 parity vs v1.54 baseline (greedy/seed/prefill_8k)
  bench         short, long_32k (36,480 tok), edit, concurrent c=3/c=4
  needle        156,851-token needle + configurable 128K/256K/512K ladder
  m6_4          M6-4 20-task battery (max_tokens=8192 for thinking tasks)
  soak          c=4 streamed mixed workload (optional per-stream ~512K context)
  timeline      read-only boot timeline receipt from both Sparks via SSH

Staging rules (Phase 0):
  - Build images on msi only; copy to asus and verify image digest or binary SHA-256 parity.
  - Back up host systemd units before changing them.
  - Both Sparks are single-tenant: never run staging and live model containers together.
  - Never print API keys, rank-secret, or other secrets.

Logging fields:
  TTFT, prefill tok/s, per-stream/aggregate decode tok/s, MTP acceptance, queue wait,
  MemAvailable min (asus/msi), swap growth (must 0.00 MiB), device_memory_bytes/peak,
  graph_cache_capture_failures_total, HTTP/request/restore failures, CUDA/NVRM/XID errors,
  and session disk usage.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

import httpx

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
RECEIPT_DIR = PROJECT_ROOT / "reports" / "receipts" / "v2"
DEFAULT_BASE_URL = "http://100.73.4.119:18402"
DEFAULT_MODEL = "DeepSeek-V4.1-Flash-1214"
V154_BASELINE = PROJECT_ROOT / "reports" / "receipts" / "v1_55" / "v154_exactness_baseline.json"

EXACTNESS_PROMPTS = [
    ("greedy_1", "List the first 15 prime numbers separated by commas, no prose.", 0.0, None, 128),
    ("greedy_2", "Write a concise Python function merge_intervals(intervals) and nothing else.", 0.0, None, 192),
    ("greedy_3", "Explain in three short sentences why RoCEv2 requires lossless Ethernet.", 0.0, None, 192),
    ("seed_1", "Give three distinct names for a red fox.", 0.7, 42, 96),
    ("seed_2", "Write a two-line poem about winter night.", 0.7, 1234, 96),
    ("seed_3", "Pick four prime numbers between 10 and 50.", 0.7, 9999, 96),
]


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def get_api_key() -> str:
    """Read the live API key from asus over SSH; never print or persist it."""
    env_key = os.environ.get("V2_API_KEY")
    if env_key:
        return env_key.strip()
    r = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "asus",
         "cat ~/.local/state/dsv41-tf-surgical/api-key"],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    return r.stdout.strip()


def _ssh(host: str, cmd: str, timeout: float = 15.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def probe_node(host: str) -> dict[str, Any]:
    cmd = (
        "awk '/^MemAvailable:|^MemFree:|^MemTotal:|^SwapTotal:|^SwapFree:/ {print $1, $2}' /proc/meminfo; "
        "echo '---GPU---'; "
        "nvidia-smi --query-gpu=name,clocks.current.graphics,power.draw,temperature.gpu,utilization.gpu "
        "--format=csv,noheader,nounits"
    )
    r = _ssh(host, cmd, timeout=15.0)
    if r.returncode != 0:
        return {"host": host, "error": r.stderr.strip()[:200], "ts": round(time.time(), 2)}
    mem_part, _, gpu_part = r.stdout.partition("---GPU---")
    mem_kb: dict[str, int] = {}
    for line in mem_part.strip().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            mem_kb[parts[0].rstrip(":")] = int(parts[1])
    gpu = [x.strip() for x in gpu_part.strip().splitlines()[0].split(",")] if gpu_part.strip() else []

    def _flt(i: int) -> float | None:
        try:
            return float(gpu[i])
        except Exception:
            return None

    return {
        "host": host,
        "ts": round(time.time(), 2),
        "mem_avail_gib": round(mem_kb.get("MemAvailable", 0) / (1024 * 1024), 3),
        "mem_free_gib": round(mem_kb.get("MemFree", 0) / (1024 * 1024), 3),
        "swap_used_mib": round((mem_kb.get("SwapTotal", 0) - mem_kb.get("SwapFree", 0)) / 1024.0, 2),
        "gpu_name": gpu[0] if len(gpu) > 0 else None,
        "gpu_clk_mhz": _flt(1),
        "gpu_power_w": _flt(2),
        "gpu_temp_c": _flt(3),
        "gpu_util_pct": _flt(4),
    }


def probe_session_disk() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for host, sub in (("asus", "sessions-r0"), ("msi", "sessions-r1")):
        r = _ssh(host, f"du -sb ~/.cache/dsv41-tf-surgical/{sub} 2>/dev/null | awk '{{print $1}}'", timeout=10.0)
        try:
            out[host] = {"sessions_bytes": int(r.stdout.strip() or "0")}
        except ValueError:
            out[host] = {"sessions_bytes": None}
    return out


def probe_vision_sidecar() -> dict[str, Any]:
    cmd = (
        "docker inspect -f '{{.State.Status}}' dsv41-tf-vision 2>/dev/null || echo 'missing'; "
        "echo '---LOG---'; docker logs --tail 20 dsv41-tf-vision 2>&1 || true"
    )
    r = _ssh("msi", cmd, timeout=15.0)
    if r.returncode != 0:
        return {"status": "ssh_error", "error": r.stderr.strip()[:120]}
    status_part, _, log_part = r.stdout.partition("---LOG---")
    hits = misses = evict = None
    res = None
    idle_line = None
    for line in log_part.strip().splitlines():
        m = re.search(r"\[hits=(\d+)\s+misses=(\d+)\s+evict=(\d+)\s+res=([^\]]+)\]", line)
        if m:
            hits, misses, evict, res = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
        if "weights unloaded" in line:
            idle_line = line.strip()
    return {
        "status": status_part.strip(),
        "hits": hits,
        "misses": misses,
        "evict": evict,
        "res": res,
        "last_idle_unload": idle_line,
    }


def kernel_error_lines(host: str) -> list[str]:
    cmd = (
        "(journalctl -k -n 300 --no-pager 2>/dev/null || dmesg | tail -n 300) | "
        "grep -iE 'nvrm|xid|cuda.*error|out of memory|oom-kill' | tail -n 10 || true"
    )
    r = _ssh(host, cmd, timeout=15.0)
    return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]


def fetch_metrics(client: httpx.Client, base_url: str) -> dict[str, float]:
    r = client.get(f"{base_url}/metrics", timeout=15.0)
    r.raise_for_status()
    out: dict[str, float] = {}
    for line in r.text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def metric_subset(m: dict[str, float]) -> dict[str, float]:
    keep_tokens = (
        "requests_running", "requests_waiting", "mtp_drafted_total", "mtp_accepted_total",
        "generation_tokens_total", "prompt_tokens_total", "prompt_tokens_cached_total",
        "restore_fallbacks_total", "graph_cache_capture_failures_total", "request_failures_total",
        "kv_cache_usage_ratio", "device_memory_bytes", "device_memory_peak_bytes", "lanes",
    )
    out: dict[str, float] = {}
    for k, v in m.items():
        if any(t in k for t in keep_tokens):
            out[k] = v
    return out


def m6_metric_deltas(m_pre: dict[str, float], m_post: dict[str, float]) -> dict[str, Any]:
    d_draft = m_post.get("tensorfold:mtp_drafted_total", 0.0) - m_pre.get("tensorfold:mtp_drafted_total", 0.0)
    d_acc = m_post.get("tensorfold:mtp_accepted_total", 0.0) - m_pre.get("tensorfold:mtp_accepted_total", 0.0)
    d_gen = m_post.get("tensorfold:generation_tokens_total", 0.0) - m_pre.get("tensorfold:generation_tokens_total", 0.0)
    d_prompt = m_post.get("tensorfold:prompt_tokens_total", 0.0) - m_pre.get("tensorfold:prompt_tokens_total", 0.0)
    d_cached = m_post.get("tensorfold:prompt_tokens_cached_total", 0.0) - m_pre.get("tensorfold:prompt_tokens_cached_total", 0.0)
    d_gfail = sum(
        v - m_pre.get(k, 0.0)
        for k, v in m_post.items()
        if "graph_cache_capture_failures_total" in k
    )
    d_rfail = sum(
        v - m_pre.get(k, 0.0)
        for k, v in m_post.items()
        if "request_failures_total" in k
    )
    d_rfb = m_post.get("tensorfold:restore_fallbacks_total", 0.0) - m_pre.get("tensorfold:restore_fallbacks_total", 0.0)
    return {
        "drafted": int(round(d_draft)),
        "accepted": int(round(d_acc)),
        "acceptance_pct": round(100.0 * d_acc / d_draft, 2) if d_draft > 0 else None,
        "generation_tokens_delta": int(round(d_gen)),
        "prompt_tokens_delta": int(round(d_prompt)),
        "cached_tokens_delta": int(round(d_cached)),
        "graph_cache_capture_failures_delta": int(round(d_gfail)),
        "request_failures_delta": int(round(d_rfail)),
        "restore_fallbacks_delta": int(round(d_rfb)),
    }


def stream_chat(
    client: httpx.Client,
    base_url: str,
    payload: dict[str, Any],
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    body = dict(payload)
    body["stream"] = True
    body.setdefault("stream_options", {"include_usage": True})
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_map: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    chunk_count = 0
    http_status = 0
    error_text: str | None = None

    try:
        with client.stream(
            "POST",
            f"{base_url}/v1/chat/completions",
            json=body,
            timeout=httpx.Timeout(timeout_s, connect=30.0),
        ) as resp:
            http_status = resp.status_code
            if resp.status_code >= 400:
                error_text = resp.read().decode("utf-8", errors="replace")[:400]
                return {
                    "ok": False,
                    "http_status": http_status,
                    "error": error_text,
                    "total_s": round(time.perf_counter() - t0, 3),
                }
            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                if not raw_line.startswith("data:"):
                    continue
                data_str = raw_line[5:].strip()
                if data_str == "[DONE]":
                    break
                evt = json.loads(data_str)
                if evt.get("usage"):
                    usage = evt["usage"]
                choices = evt.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                c = delta.get("content")
                rc = delta.get("reasoning_content") or delta.get("reasoning")
                tcs = delta.get("tool_calls")
                if (c or rc or tcs) and first_tok_t is None:
                    first_tok_t = time.perf_counter()
                if c:
                    content_parts.append(c)
                    chunk_count += 1
                if rc:
                    reasoning_parts.append(rc)
                    chunk_count += 1
                if tcs:
                    chunk_count += 1
                    for tc in tcs:
                        idx = tc.get("index", 0)
                        entry = tool_calls_map.setdefault(
                            idx,
                            {"id": tc.get("id", ""), "type": "function",
                             "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]
    except Exception as exc:
        return {
            "ok": False,
            "http_status": http_status,
            "error": f"{type(exc).__name__}: {exc}"[:400],
            "total_s": round(time.perf_counter() - t0, 3),
        }

    t1 = time.perf_counter()
    total_s = t1 - t0
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else total_s
    decode_s = max(1e-6, t1 - first_tok_t) if first_tok_t is not None else max(1e-6, total_s)
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", chunk_count))
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    decode_tok_s = (
        (completion_tokens - 1) / decode_s
        if completion_tokens > 1 and decode_s > 0.005
        else completion_tokens / total_s
        if total_s > 0 else 0.0
    )
    return {
        "ok": True,
        "http_status": http_status,
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "tool_calls": [tool_calls_map[i] for i in sorted(tool_calls_map)],
        "finish_reason": finish_reason,
        "usage": usage,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft_s, 4),
        "decode_s": round(decode_s, 4),
        "total_s": round(total_s, 4),
        "decode_tok_s": round(decode_tok_s, 2),
        "prefill_tok_s": round(prompt_tokens / max(1e-6, ttft_s), 2),
    }


def make_unique_document(target_tokens: int, seed: int, salt: str = "v2doc") -> str:
    """Deterministic structured log text near target_tokens (~48.5 tokens per line)."""
    rng = random.Random(seed)
    nouns = [
        "turbine", "manifold", "capacitor", "spectrograph", "altimeter", "oscillator",
        "gyrometer", "telemetry", "cryostat", "interferometer", "chronometer", "actuator",
        "transducer", "barometer", "magnetometer", "thermocouple", "accelerometer", "resonator",
    ]
    adjs = [
        "nominal", "calibrated", "differential", "harmonic", "auxiliary", "redundant",
        "cryogenic", "synchronous", "axial", "radial", "meridional", "azimuthal",
        "transient", "persistent", "buffered", "filtered", "resonant", "damped",
    ]
    sectors = ["North", "South", "East", "West", "Core", "Rim", "Upper", "Lower", "Apex", "Nadir"]
    lines = [
        f"UNIQUE_RUN_SALT={salt}-{seed}-{rng.randrange(10**9, 10**10)}",
        "BEGIN ENGINEERING LOG ARCHIVE:",
    ]
    n_lines = max(20, int(target_tokens / 48.5))
    for i in range(n_lines):
        a1, n1 = rng.choice(adjs), rng.choice(nouns)
        a2, n2 = rng.choice(adjs), rng.choice(nouns)
        lines.append(
            f"[REC-{i:06d}] Sector={rng.choice(sectors)}-{rng.randrange(100000, 999999)} "
            f"unit={a1}_{n1} coupled_to={a2}_{n2} flux={rng.uniform(10.0, 999.9):.2f}mW "
            f"temp={rng.uniform(-45.0, 85.0):.2f}C status=verified_cycle_{i % 97}."
        )
    lines.append("END ENGINEERING LOG ARCHIVE.")
    return "\n".join(lines)


def build_needle_prompt(target_tokens: int, needle: str, seed: int = 2026, depth: float = 0.5) -> str:
    lines: list[str] = []
    header = make_unique_document(max(100, target_tokens), seed, salt="needle").splitlines()
    insert_at = max(2, min(len(header) - 2, int(len(header) * depth)))
    lines.extend(header[:insert_at])
    lines.append(needle)
    lines.extend(header[insert_at:])
    lines.append(
        "\nQuestion: What is the exact calibration_code from CRITICAL_NEEDLE_V155? "
        "Reply with just the code."
    )
    return "\n".join(lines)


def run_exactness(base_url: str, model: str, api_key: str, out: pathlib.Path, baseline_path: pathlib.Path) -> dict[str, Any]:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    headers = {"Authorization": f"Bearer {api_key}"}
    results: dict[str, Any] = {}
    mismatches = 0
    with httpx.Client(headers=headers, timeout=httpx.Timeout(300.0, connect=30.0)) as client:
        for name, prompt, temp, seed, max_tok in EXACTNESS_PROMPTS:
            payload: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temp,
                "max_tokens": max_tok,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if seed is not None:
                payload["seed"] = seed
                payload["top_p"] = 0.95
            t0 = time.perf_counter()
            r = client.post(f"{base_url}/v1/chat/completions", json=payload)
            elapsed = time.perf_counter() - t0
            r.raise_for_status()
            data = r.json()
            msg = data["choices"][0]["message"]
            text = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
            sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            match = baseline.get(name, {}).get("sha256") == sha
            if not match:
                mismatches += 1
            results[name] = {
                "sha256": sha,
                "match": match,
                "text_head": (msg.get("content") or "")[:120],
                "usage": data.get("usage", {}),
                "elapsed_s": round(elapsed, 3),
                "finish_reason": data["choices"][0].get("finish_reason"),
            }
            print(f"{name}: MATCH={match} sha={sha[:12]} elapsed={elapsed:.2f}s", flush=True)

        big_text = " ".join(
            f"Token item {i} records calibrated sensor alpha-{i % 17} beta-{i % 31}." for i in range(520)
        )
        payload_8k = {
            "model": model,
            "messages": [{
                "role": "user",
                "content": f"Context:\n{big_text}\n\nQuestion: What is the first item number in the context? Reply with just the number.",
            }],
            "temperature": 0.0,
            "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.perf_counter()
        r = client.post(f"{base_url}/v1/chat/completions", json=payload_8k)
        elapsed = time.perf_counter() - t0
        r.raise_for_status()
        data = r.json()
        msg = data["choices"][0]["message"]
        text = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        match = baseline.get("prefill_8k", {}).get("sha256") == sha
        if not match:
            mismatches += 1
        results["prefill_8k"] = {
            "sha256": sha,
            "match": match,
            "text_head": (msg.get("content") or "")[:120],
            "usage": data.get("usage", {}),
            "elapsed_s": round(elapsed, 3),
            "finish_reason": data["choices"][0].get("finish_reason"),
        }
        print(f"prefill_8k: MATCH={match} sha={sha[:12]} prompt={results['prefill_8k']['usage'].get('prompt_tokens')}", flush=True)

    receipt = {
        "task": "V2-exactness",
        "timestamp_utc": utc_now(),
        "endpoint": f"{base_url}/v1",
        "model": model,
        "baseline": str(baseline_path),
        "mismatches": mismatches,
        "exact_7_of_7": mismatches == 0,
        "results": results,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def run_bench(base_url: str, model: str, api_key: str, out: pathlib.Path) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}"}
    with httpx.Client(headers=headers, timeout=httpx.Timeout(900.0, connect=30.0)) as client:
        m_pre = fetch_metrics(client, base_url)
        mem_pre = {"asus": probe_node("asus"), "msi": probe_node("msi")}

        def one(payload: dict[str, Any]) -> dict[str, Any]:
            res = stream_chat(client, base_url, payload, timeout_s=900.0)
            return {k: res.get(k) for k in (
                "ok", "http_status", "error", "prompt_tokens", "cached_tokens", "completion_tokens",
                "ttft_s", "decode_tok_s", "prefill_tok_s", "total_s", "finish_reason",
            ) if k in res}

        short_prompt = "List the first 15 prime numbers separated by commas, no prose."
        long_prompt = (
            make_unique_document(36000, seed=3201, salt="long32k")
            + "\n\nSummarize the dominant telemetry sector in one sentence."
        )
        edit_src = "\n".join(
            f"def fn_{i:03d}(x: int) -> int:\n    return x + {i}\n" for i in range(48)
        )
        edit_prompt = (
            "Rewrite every function name fn_NNN to g_NNN while preserving behavior and order. "
            "Output only code.\n\n" + edit_src
        )

        base_req = {
            "model": model,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        short = one({**base_req, "max_tokens": 128,
                     "messages": [{"role": "user", "content": short_prompt}]})
        long_32k = one({**base_req, "max_tokens": 256,
                        "messages": [{"role": "user", "content": long_prompt}]})
        edit = one({**base_req, "max_tokens": 512,
                    "messages": [{"role": "user", "content": edit_prompt}]})

        conc_prompt = (
            "Write a concise Python function implementing binary search on a sorted list, "
            "with docstring and edge cases."
        )

        def conc_run(conc: int) -> dict[str, Any]:
            payloads = [
                {
                    "model": model,
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": f"[stream-{i}] {conc_prompt}"}],
                }
                for i in range(conc)
            ]
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                futs = [ex.submit(stream_chat, client, base_url, p) for p in payloads]
                streams = [f.result() for f in futs]
            wall = time.monotonic() - t0
            ok_streams = [s for s in streams if s.get("ok")]
            total_comp = sum(s.get("completion_tokens", 0) for s in ok_streams)
            return {
                "wall_s": round(wall, 3),
                "streams": streams,
                "ok_count": len(ok_streams),
                "agg_tok_s": round(total_comp / max(1e-6, wall), 2),
            }

        c3 = conc_run(3)
        c4 = conc_run(4)

        m_post = fetch_metrics(client, base_url)
        mem_post = {"asus": probe_node("asus"), "msi": probe_node("msi")}

    receipt = {
        "task": "V2-bench",
        "timestamp_utc": utc_now(),
        "endpoint": f"{base_url}/v1",
        "model": model,
        "short": short,
        "long_32k": long_32k,
        "edit": edit,
        "concurrent_c3": c3,
        "concurrent_c4": c4,
        "metrics_delta": m6_metric_deltas(m_pre, m_post),
        "mem_pre": mem_pre,
        "mem_post": mem_post,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[BENCH] short decode={short.get('decode_tok_s')} long32k prefill={long_32k.get('prefill_tok_s')} "
          f"edit decode={edit.get('decode_tok_s')} c4 agg={c4.get('agg_tok_s')}", flush=True)
    return receipt


def run_needle(base_url: str, model: str, api_key: str, out: pathlib.Path,
               lengths: list[int] | None = None, standard_156k: bool = True) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}"}
    results: dict[str, Any] = {}
    with httpx.Client(headers=headers, timeout=httpx.Timeout(900.0, connect=30.0)) as client:
        m_pre = fetch_metrics(client, base_url)
        if standard_156k:
            chunk = "Log entry: service=gateway region=us-west status=ok latency_ms=12.4 note=routine_heartbeat_check.\n"
            half_n = 2800
            needle_line = "CRITICAL_NEEDLE_V155: calibration_code=ALPHA-7742-ZETA.\n"
            prompt = (
                chunk * half_n + needle_line + chunk * half_n
                + "\nQuestion: What is the exact calibration_code from CRITICAL_NEEDLE_V155? Reply with just the code."
            )
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 32,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            res = stream_chat(client, base_url, payload, timeout_s=600.0)
            ans = (res.get("content") or "").strip()
            ok = ("ALPHA-7742-ZETA" in ans) and res.get("ok", False)
            results["needle_156k"] = {
                "ok": ok,
                "prompt_tokens": res.get("prompt_tokens"),
                "elapsed_s": res.get("total_s"),
                "prefill_tok_s": res.get("prefill_tok_s"),
                "ttft_s": res.get("ttft_s"),
                "answer": ans[:120],
                "error": res.get("error"),
                "http_status": res.get("http_status"),
            }
            print(f"[NEEDLE 156k] ok={ok} tokens={res.get('prompt_tokens')} "
                  f"prefill={res.get('prefill_tok_s')} ans={ans[:60]!r}", flush=True)

        for target in (lengths or []):
            code = f"ALPHA-{target % 10000:04d}-ZETA"
            prompt = build_needle_prompt(target, f"CRITICAL_NEEDLE_V155: calibration_code={code}.", seed=target)
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 32,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            res = stream_chat(client, base_url, payload, timeout_s=900.0)
            ans = (res.get("content") or "").strip()
            ok = (code in ans) and res.get("ok", False)
            results[f"needle_{target}"] = {
                "ok": ok,
                "prompt_tokens": res.get("prompt_tokens"),
                "elapsed_s": res.get("total_s"),
                "prefill_tok_s": res.get("prefill_tok_s"),
                "ttft_s": res.get("ttft_s"),
                "answer": ans[:120],
                "error": res.get("error"),
                "http_status": res.get("http_status"),
            }
            print(f"[NEEDLE {target}] ok={ok} tokens={res.get('prompt_tokens')} "
                  f"prefill={res.get('prefill_tok_s')} ans={ans[:60]!r}", flush=True)

        m_post = fetch_metrics(client, base_url)
    receipt = {
        "task": "V2-needle",
        "timestamp_utc": utc_now(),
        "endpoint": f"{base_url}/v1",
        "model": model,
        "results": results,
        "all_ok": all(v.get("ok") for v in results.values()) if results else False,
        "metrics_delta": m6_metric_deltas(m_pre, m_post),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def run_m6_4(base_url: str, model: str, api_key: str, out: pathlib.Path, label: str) -> dict[str, Any]:
    m6_script = pathlib.Path("/home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/scripts")
    if str(m6_script) not in sys.path:
        sys.path.insert(0, str(m6_script))
    try:
        import m6_topk_intelligence_sweep as m6  # type: ignore
    except Exception as exc:
        raise SystemExit(f"Unable to import m6_topk_intelligence_sweep from {m6_script}: {exc}")

    headers = {"Authorization": f"Bearer {api_key}"}
    tasks = m6.build_20_tasks()
    with httpx.Client(headers=headers, timeout=httpx.Timeout(1200.0, connect=30.0)) as client:
        m0 = fetch_metrics(client, base_url)
        mem_pre = {"asus": probe_node("asus"), "msi": probe_node("msi")}
        t_batt_0 = time.monotonic()
        task_results: list[dict[str, Any]] = []
        domain_pass: dict[str, list[int]] = {}
        think_tok_ests: list[int] = []
        thinking_comp: list[int] = []

        for idx, task in enumerate(tasks):
            orig_max = task["max_tokens"]
            max_toks = 8192 if task["thinking"] else orig_max
            t0 = time.monotonic()
            payload: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": task["prompt"]}],
                "max_tokens": max_toks,
                "temperature": 0.0,
                "seed": 2026 + idx,
                "chat_template_kwargs": {"thinking": bool(task["thinking"])},
            }
            if "tools" in task:
                payload["tools"] = task["tools"]
                payload["tool_choice"] = "auto"
            resp = client.post(f"{base_url}/v1/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
            elapsed_s = time.monotonic() - t0
            choice = data["choices"][0]
            msg = choice["message"]
            finish_reason = choice.get("finish_reason")
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            usage = data.get("usage") or {}
            comp_toks = int(usage.get("completion_tokens", 0))
            prompt_toks = int(usage.get("prompt_tokens", 0))

            est_think_toks = 0
            if task["thinking"]:
                thinking_comp.append(comp_toks)
                total_chars = max(1, len(reasoning) + len(content))
                est_think_toks = int(round(comp_toks * (len(reasoning) / total_chars))) if reasoning else 0
                think_tok_ests.append(est_think_toks)

            passed = False
            detail = ""
            if task["domain"] == "coding":
                code = m6.extract_python_code(content)
                passed, detail = m6.run_code_grader(code, task["test_harness"])
            elif "expected_int" in task:
                got_int = m6.extract_final_int(content)
                passed = got_int == task["expected_int"]
                detail = f"got={got_int} exp={task['expected_int']}"
            elif "dsml_check" in task:
                passed, detail = m6.grade_dsml_task(task["dsml_check"], msg)
            elif "expected_substrings" in task:
                passed = all(sub in content for sub in task["expected_substrings"])
                detail = f"matched={passed} preview={content[:80]!r}"

            dom = task["domain"]
            domain_pass.setdefault(dom, [0, 0])[1] += 1
            if passed:
                domain_pass[dom][0] += 1

            rec = {
                "id": task["id"],
                "domain": dom,
                "thinking": task["thinking"],
                "max_tokens_used": max_toks,
                "orig_max_tokens": orig_max,
                "finish_reason": finish_reason,
                "passed": passed,
                "detail": detail[:180],
                "elapsed_s": round(elapsed_s, 3),
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "reasoning_chars": len(reasoning),
                "content_chars": len(content),
                "est_think_tokens": est_think_toks,
            }
            task_results.append(rec)
            print(
                f"[{label}] {idx+1:02d}/20 {task['id']:18s} pass={str(passed):5s} "
                f"fin={finish_reason} t={elapsed_s:5.2f}s comp={comp_toks:4d} think_est={est_think_toks:4d}",
                flush=True,
            )

        battery_wall_s = time.monotonic() - t_batt_0
        m1 = fetch_metrics(client, base_url)
        mem_post = {"asus": probe_node("asus"), "msi": probe_node("msi")}
        dmesg_err = {"asus": kernel_error_lines("asus"), "msi": kernel_error_lines("msi")}

    delta = m6_metric_deltas(m0, m1)
    total_passed = sum(1 for r in task_results if r["passed"])
    truncated = sum(1 for r in task_results if r["finish_reason"] == "length")
    receipt = {
        "task": "V2-M6-4-max8192",
        "label": label,
        "timestamp_utc": utc_now(),
        "endpoint": f"{base_url}/v1",
        "model": model,
        "max_tokens_thinking": 8192,
        "total_passed": total_passed,
        "total_tasks": len(task_results),
        "truncated_tasks": truncated,
        "pass_rate_pct": round(100.0 * total_passed / len(task_results), 2),
        "per_domain": {
            d: {"passed": v[0], "total": v[1], "pct": round(100.0 * v[0] / v[1], 1)}
            for d, v in domain_pass.items()
        },
        "battery_wall_s": round(battery_wall_s, 2),
        "total_completion_tokens": sum(r["completion_tokens"] for r in task_results),
        "mean_think_tokens_on_reasoning_tasks": round(sum(think_tok_ests) / max(1, len(think_tok_ests)), 1),
        "mean_comp_tokens_on_reasoning_tasks": round(sum(thinking_comp) / max(1, len(thinking_comp)), 1),
        "mtp_delta": delta,
        "dmesg_cuda_nvrm_errors": dmesg_err,
        "mem_pre": mem_pre,
        "mem_post": mem_post,
        "swap_delta_mib": {
            "asus": round(mem_post["asus"]["swap_used_mib"] - mem_pre["asus"]["swap_used_mib"], 2),
            "msi": round(mem_post["msi"]["swap_used_mib"] - mem_pre["msi"]["swap_used_mib"], 2),
        },
        "metrics_pre": metric_subset(m0),
        "metrics_post": metric_subset(m1),
        "tasks": task_results,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[M6-4 DONE] {total_passed}/20 truncated={truncated} wall={battery_wall_s:.1f}s", flush=True)
    return receipt


def build_stream_prefix(stream_id: int, target_tokens: int) -> str:
    if target_tokens <= 0:
        return "\n".join(
            f"Stream-{stream_id} Telemetry Block {i:04d}: rank0_roce_bw=24.3GBps rank1_roce_bw=24.1GBps "
            f"engram_hit_rate=0.942 kv_pool_used=0.18 temp_c=61 clk_mhz=2410 status=NOMINAL"
            for i in range(260)
        )
    return make_unique_document(target_tokens, seed=9000 + stream_id, salt=f"stream{stream_id}")


SOAK_PROMPTS = [
    ("code", False, 512,
     "Write a clean, well-documented Python implementation of a lock-free ring buffer wrapper "
     "plus an LRU cache with byte-size eviction limits and unit tests using pytest."),
    ("think", True, 1024,
     "In a 2-node TP=2 serving cluster running a Mixture-of-Experts model with 256 routed experts "
     "(top-6 active per token) and FP8 MLA KV cache, derive the exact break-even batch size where "
     "prefill compute transitions from memory-bandwidth bound to compute bound on GB10 hardware. "
     "Show every assumption and equation step by step."),
    ("dsml", False, 256,
     "Return a compact JSON object with keys host, metrics, include_swap for querying asus memory telemetry."),
    ("code_think", True, 1024,
     "Implement a Python function `min_cost_max_flow(n, edges, s, t)` using successive shortest "
     "augmenting paths with Johnson potentials and heapq. Explain time complexity and edge cases "
     "before giving the code."),
]


def run_soak(
    base_url: str,
    model: str,
    api_key: str,
    out: pathlib.Path,
    label: str,
    duration_s: int,
    concurrency: int,
    context_tokens: int,
    sample_interval_s: float,
    mem_floor_gib: float,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}"}
    mon_client = httpx.Client(headers=headers, timeout=httpx.Timeout(30.0, connect=10.0))
    m_pre = fetch_metrics(mon_client, base_url)
    mem_pre = {"asus": probe_node("asus"), "msi": probe_node("msi")}
    vision_pre = probe_vision_sidecar()
    dmesg_pre = {"asus": kernel_error_lines("asus"), "msi": kernel_error_lines("msi")}
    disk_pre = probe_session_disk()

    stop_event = threading.Event()
    samples: list[dict[str, Any]] = []
    stats_lock = threading.Lock()
    req_stats: list[dict[str, Any]] = []
    errors: list[str] = []

    def monitor_loop() -> None:
        t0 = time.monotonic()
        while not stop_event.is_set():
            elapsed = round(time.monotonic() - t0, 1)
            sa = probe_node("asus")
            sm = probe_node("msi")
            vis = probe_vision_sidecar()
            try:
                mm = fetch_metrics(mon_client, base_url)
                ms: dict[str, Any] = {
                    "running": mm.get("tensorfold:requests_running"),
                    "waiting": mm.get("tensorfold:requests_waiting"),
                    "mtp_drafted": mm.get("tensorfold:mtp_drafted_total"),
                    "mtp_accepted": mm.get("tensorfold:mtp_accepted_total"),
                    "gen_toks": mm.get("tensorfold:generation_tokens_total"),
                    "prompt_toks": mm.get("tensorfold:prompt_tokens_total"),
                    "cached_toks": mm.get("tensorfold:prompt_tokens_cached_total"),
                    "graph_fail": sum(v for k, v in mm.items() if "graph_cache_capture_failures_total" in k),
                    "req_fail": sum(v for k, v in mm.items() if "request_failures_total" in k),
                    "restore_fb": mm.get("tensorfold:restore_fallbacks_total"),
                    "device_mem_bytes": mm.get("tensorfold:device_memory_bytes"),
                    "device_mem_peak_bytes": mm.get("tensorfold:device_memory_peak_bytes"),
                    "kv_usage": mm.get('tensorfold:kv_cache_usage_ratio{pool="0"}'),
                }
            except Exception as exc:
                ms = {"error": str(exc)[:120]}
            row = {"t_s": elapsed, "ts": utc_now(), "asus": sa, "msi": sm, "metrics": ms, "vision": vis}
            samples.append(row)
            print(
                f"[SOAK {elapsed:7.1f}s] mem=({sa.get('mem_avail_gib')}/{sm.get('mem_avail_gib')} GiB) "
                f"swap=({sa.get('swap_used_mib')}/{sm.get('swap_used_mib')} MiB) "
                f"run={ms.get('running')} wait={ms.get('waiting')}",
                flush=True,
            )
            stop_event.wait(sample_interval_s)

    mon_thread = threading.Thread(target=monitor_loop, daemon=True)
    mon_thread.start()

    t_start = time.monotonic()
    t_end = t_start + duration_s

    def worker(stream_id: int) -> None:
        rng = random.Random(2026 + stream_id)
        prefix = build_stream_prefix(stream_id, context_tokens)
        client = httpx.Client(headers=headers, timeout=httpx.Timeout(1800.0, connect=30.0))
        turn = 0
        while time.monotonic() < t_end:
            kind, thinking, max_toks, prompt_body = SOAK_PROMPTS[(turn + stream_id) % len(SOAK_PROMPTS)]
            user_msg = (
                f"{prefix}\n\n[Turn {turn} | Stream {stream_id} | {rng.randint(100, 9999)}]\n{prompt_body}"
            )
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": user_msg}],
                "max_tokens": max_toks,
                "temperature": 0.2 if thinking else 0.0,
                "seed": 10000 + stream_id * 100 + turn,
                "chat_template_kwargs": {"thinking": thinking},
            }
            req_t0 = time.monotonic()
            res = stream_chat(client, base_url, payload, timeout_s=1800.0)
            elapsed = time.monotonic() - req_t0
            if res.get("ok"):
                rec = {
                    "stream": stream_id,
                    "turn": turn,
                    "kind": kind,
                    "thinking": thinking,
                    "elapsed_s": round(elapsed, 3),
                    "ttft_s": res.get("ttft_s"),
                    "prefill_tok_s": res.get("prefill_tok_s"),
                    "decode_tok_s": res.get("decode_tok_s"),
                    "prompt_tokens": res.get("prompt_tokens"),
                    "cached_tokens": res.get("cached_tokens"),
                    "completion_tokens": res.get("completion_tokens"),
                    "finish_reason": res.get("finish_reason"),
                }
                with stats_lock:
                    req_stats.append(rec)
            else:
                err_msg = f"s={stream_id} turn={turn} http={res.get('http_status')} err={res.get('error')}"
                with stats_lock:
                    errors.append(err_msg)
                print(f"[SOAK ERR] {err_msg}", flush=True)
                time.sleep(2.0)
            turn += 1
        client.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(worker, i) for i in range(concurrency)]
        for f in futs:
            f.result()

    wall_s = time.monotonic() - t_start
    stop_event.set()
    mon_thread.join(timeout=20)

    time.sleep(3.0)
    m_post = fetch_metrics(mon_client, base_url)
    mem_post = {"asus": probe_node("asus"), "msi": probe_node("msi")}
    vision_post = probe_vision_sidecar()
    dmesg_post = {"asus": kernel_error_lines("asus"), "msi": kernel_error_lines("msi")}
    disk_post = probe_session_disk()

    # Single-stream high-effort thinking probe (DRAFT_AUTOSKIP guard)
    single_probe: dict[str, Any] = {}
    try:
        p_t0 = time.monotonic()
        r = mon_client.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{
                    "role": "user",
                    "content": (
                        "Derive the exact expected number of probes for linear probing in a hash table "
                        "at load factor alpha for both successful and unsuccessful searches, and prove "
                        "why it diverges as alpha -> 1. Include a short numerical table for alpha in "
                        "[0.5, 0.75, 0.9, 0.95]."
                    ),
                }],
                "max_tokens": 2048,
                "temperature": 0.0,
                "seed": 4242,
                "chat_template_kwargs": {"thinking": True},
            },
            timeout=600.0,
        )
        r.raise_for_status()
        pdata = r.json()
        p_wall = time.monotonic() - p_t0
        p_comp = int((pdata.get("usage") or {}).get("completion_tokens", 0))
        single_probe = {
            "wall_s": round(p_wall, 2),
            "completion_tokens": p_comp,
            "tok_s": round(p_comp / max(0.01, p_wall), 2),
            "finish_reason": pdata["choices"][0].get("finish_reason"),
        }
    except Exception as exc:
        single_probe = {"error": str(exc)[:200]}

    node_summary: dict[str, Any] = {}
    for host in ("asus", "msi"):
        mems = [s[host]["mem_avail_gib"] for s in samples if "mem_avail_gib" in s[host]]
        swaps = [s[host]["swap_used_mib"] for s in samples if "swap_used_mib" in s[host]]
        base_sw = mem_pre[host].get("swap_used_mib", swaps[0] if swaps else 0.0)
        node_summary[host] = {
            "mem_avail_gib_min": min(mems) if mems else None,
            "mem_avail_gib_max": max(mems) if mems else None,
            "mem_avail_gib_end": mem_post[host].get("mem_avail_gib"),
            "swap_used_mib_pre": base_sw,
            "swap_used_mib_max": max(swaps) if swaps else None,
            "swap_used_mib_end": mem_post[host].get("swap_used_mib"),
            "swap_growth_max_mib": round(max(0.0, max(swaps) - base_sw), 2) if swaps else None,
            "swap_growth_end_mib": round(max(0.0, mem_post[host].get("swap_used_mib", 0.0) - base_sw), 2),
        }

    delta = m6_metric_deltas(m_pre, m_post)
    total_comp = sum(r["completion_tokens"] for r in req_stats)
    new_errors = {
        h: [ln for ln in dmesg_post[h] if ln not in dmesg_pre[h]]
        for h in ("asus", "msi")
    }
    gates = {
        "duration_ge_1800s": wall_s >= 1800.0,
        "swap_growth_zero_asus": (node_summary["asus"]["swap_growth_max_mib"] or 0.0) == 0.0,
        "swap_growth_zero_msi": (node_summary["msi"]["swap_growth_max_mib"] or 0.0) == 0.0,
        "mem_avail_floor_asus": (node_summary["asus"]["mem_avail_gib_min"] or 0.0) >= mem_floor_gib,
        "mem_avail_floor_msi": (node_summary["msi"]["mem_avail_gib_min"] or 0.0) >= mem_floor_gib,
        "graph_cache_capture_failures_zero": delta["graph_cache_capture_failures_delta"] == 0,
        "request_failures_zero": delta["request_failures_delta"] == 0,
        "restore_fallbacks_zero": delta["restore_fallbacks_delta"] == 0,
        "http_errors_zero": len(errors) == 0,
        "cuda_nvrm_errors_zero": not new_errors["asus"] and not new_errors["msi"],
    }

    receipt = {
        "task": "V2-c4-soak",
        "label": label,
        "timestamp_utc": utc_now(),
        "endpoint": f"{base_url}/v1",
        "model": model,
        "concurrency": concurrency,
        "context_tokens_per_stream": context_tokens,
        "wall_s": round(wall_s, 2),
        "completed_requests": len(req_stats),
        "http_errors": errors[:20],
        "http_error_count": len(errors),
        "total_prompt_tokens_req": sum(r["prompt_tokens"] or 0 for r in req_stats),
        "total_cached_tokens_req": sum(r["cached_tokens"] or 0 for r in req_stats),
        "total_completion_tokens_req": total_comp,
        "aggregate_decode_tok_s": round(total_comp / max(1.0, wall_s), 2),
        "mtp_delta": delta,
        "single_stream_thinking_probe": single_probe,
        "node_summary": node_summary,
        "vision_pre": vision_pre,
        "vision_post": vision_post,
        "session_disk_pre": disk_pre,
        "session_disk_post": disk_post,
        "dmesg_pre": dmesg_pre,
        "dmesg_post": dmesg_post,
        "new_kernel_errors": new_errors,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "metrics_pre": metric_subset(m_pre),
        "metrics_post": metric_subset(m_post),
        "samples": samples,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[SOAK DONE] wall={wall_s:.1f}s reqs={len(req_stats)} errs={len(errors)} "
          f"agg_tok_s={receipt['aggregate_decode_tok_s']} gates={receipt['all_gates_passed']}", flush=True)
    return receipt


def run_timeline(out: pathlib.Path) -> dict[str, Any]:
    """Collect a read-only boot timeline summary from both Sparks (no live changes)."""
    def collect(host: str) -> dict[str, Any]:
        cmd = (
            "docker inspect dsv41-tf --format 'tf_started={{.State.StartedAt}} image={{.Config.Image}}' 2>/dev/null || true; "
            "docker inspect dsv41-tf-vision --format 'vision_started={{.State.StartedAt}}' 2>/dev/null || true; "
            "systemctl --user show dsv41-tf-rank0.service dsv41-tf-rank1.service 2>/dev/null | grep -E 'Id=|ActiveEnterTimestamp=' || true; "
            "journalctl --user -u dsv41-tf-rank0.service -u dsv41-tf-rank1.service --since 'today' --no-pager 2>/dev/null | "
            "grep -E 'Started dsv41-tf|dsv41 load:|kv: rank|draft costs:|serving DeepSeek|rank 1: loaded|listening on' | tail -n 30 || true"
        )
        r = _ssh(host, cmd, timeout=20.0)
        return {"host": host, "raw_lines": [ln for ln in r.stdout.splitlines() if ln.strip()]}

    receipt = {
        "task": "V2-boot-timeline",
        "timestamp_utc": utc_now(),
        "asus": collect("asus"),
        "msi": collect("msi"),
        "sample_prompt_tokens_156k": 156851,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="TensorFold-Surgical V2 paired A/B harness")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--mode", choices=[
        "exactness", "bench", "needle", "m6_4", "soak", "timeline",
    ], required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--baseline-json", default=str(V154_BASELINE))
    ap.add_argument("--label", default="v2-staging")
    ap.add_argument("--lengths", default="")
    ap.add_argument("--no-156k", action="store_true")
    ap.add_argument("--duration-s", type=int, default=1860)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--context-tokens", type=int, default=0,
                    help="Per-stream shared prefix target tokens (e.g. 500000 for ~512K soak)")
    ap.add_argument("--sample-interval-s", type=float, default=30.0)
    ap.add_argument("--mem-floor-gib", type=float, default=3.0)
    args = ap.parse_args()

    RECEIPT_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "timeline":
        out = pathlib.Path(args.out) if args.out else RECEIPT_DIR / "boot_timeline_latest.json"
        run_timeline(out)
        print(f"wrote {out}")
        return

    api_key = get_api_key()
    out = pathlib.Path(args.out) if args.out else RECEIPT_DIR / f"v2_{args.mode}_{args.label}.json"

    if args.mode == "exactness":
        r = run_exactness(args.base_url, args.model, api_key, out, pathlib.Path(args.baseline_json))
        if r["mismatches"] != 0:
            raise SystemExit(f"exactness mismatches: {r['mismatches']}")
    elif args.mode == "bench":
        run_bench(args.base_url, args.model, api_key, out)
    elif args.mode == "needle":
        lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
        run_needle(args.base_url, args.model, api_key, out,
                   lengths=lengths, standard_156k=not args.no_156k)
    elif args.mode == "m6_4":
        run_m6_4(args.base_url, args.model, api_key, out, args.label)
    elif args.mode == "soak":
        run_soak(args.base_url, args.model, api_key, out, args.label,
                 args.duration_s, args.concurrency, args.context_tokens,
                 args.sample_interval_s, args.mem_floor_gib)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
