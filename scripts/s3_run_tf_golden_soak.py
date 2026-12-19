#!/usr/bin/env python3
"""
TensorFold-Surgical (`dsv41-tensorfold-a`) — Milestone S3-4 Dual-Node c=4 Autonomous Agentic Soak
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).

Reuses the exact `bench.soak` multi-track workspace generators (Tracks A, B, C, D),
`run_autonomous_worker`, and `evaluate_worker_workspace` Cryptographic Oracles with
identical settings to Surgical V3 M7-4 while leaving `dsv41-surgical-v3/scripts/*`
and `bench/soak/*` 100% untouched.

Upgrades the 15s dual-node SSH telemetry sidecar for TensorFold-Surgical (`dsv41-tf` +
`dsv41-tf-vision` on :18402), parsing native `tensorfold:*` Prometheus counters:
  - tensorfold:mtp_drafted_total / tensorfold:mtp_accepted_total -> DSpark alpha
  - tensorfold:prompt_tokens_total / tensorfold:prompt_tokens_cached_total -> prefix hit %
  - tensorfold:kv_cache_usage_ratio
  - tensorfold:requests_running
  - tensorfold:kept_tool_calls_malformed_total
  - tensorfold:request_failures_total
plus dual-node MemAvailable, SwapUsed, GPU temp/power/clock, NVMe read stats, and
container status (`dsv41-tf` + `dsv41-tf-vision`).
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import httpx  # noqa: E402

from bench.runner import detect_model_info, percentile  # noqa: E402
from bench.soak.agent_loop import WORKER_TOOLS, _stream_agent_turn, run_autonomous_worker  # noqa: E402
from bench.soak.generator import (  # noqa: E402
    generate_track_a_workspace,
    generate_track_b_workspace,
    generate_track_c_workspace,
    generate_track_d_workspace,
)
from bench.soak.oracle import evaluate_worker_workspace  # noqa: E402
from bench.telemetry import _run_ssh  # noqa: E402

TF_PROM_KEYS = (
    "tensorfold:mtp_drafted_total",
    "tensorfold:mtp_accepted_total",
    "tensorfold:spec_decode_num_draft_tokens_total",
    "tensorfold:spec_decode_num_accepted_tokens_total",
    "tensorfold:prompt_tokens_total",
    "tensorfold:prompt_tokens_cached_total",
    "tensorfold:kv_cache_usage_ratio",
    "tensorfold:requests_running",
    "tensorfold:kept_tool_calls_malformed_total",
    "tensorfold:request_failures_total",
)


def _parse_tf_prom_metrics(raw: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in raw.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        name_part, val_str = parts
        try:
            val = float(val_str)
        except ValueError:
            continue
        base = name_part.split("{", 1)[0]
        if base in TF_PROM_KEYS:
            out[base] = out.get(base, 0.0) + val
    return out


def _parse_node_probe(raw: str) -> dict[str, Any]:
    rec: dict[str, Any] = {}
    hw_part, _, prom_part = raw.partition("---PROM---")
    for ln in (x.strip() for x in hw_part.splitlines() if x.strip()):
        if ln.startswith("GPU "):
            g_parts = [p.strip() for p in ln[4:].split(",")]
            rec["temp_c"] = float(g_parts[0]) if len(g_parts) > 0 and g_parts[0] not in ("", "[N/A]", "N/A") else None
            rec["power_w"] = float(g_parts[1]) if len(g_parts) > 1 and g_parts[1] not in ("", "[N/A]", "N/A") else None
            rec["clock_mhz"] = float(g_parts[2]) if len(g_parts) > 2 and g_parts[2] not in ("", "[N/A]", "N/A") else None
            rec["pstate"] = g_parts[3] if len(g_parts) > 3 else ""
        elif ln.startswith("MEM "):
            parts = ln.split()
            if len(parts) >= 3:
                rec["mem_avail_gib"] = round(float(parts[1]) / 1048576.0, 3)
                rec["swap_used_mib"] = round(float(parts[2]) / 1024.0, 2)
        elif ln.startswith("NVME "):
            parts = ln.split()
            if len(parts) >= 3:
                rec["nvme_read_ios"] = int(parts[1])
                rec["nvme_read_sectors"] = int(parts[2])
        elif ln.startswith("CONT "):
            parts = ln.split()
            rec["container_running"] = (parts[1].lower() == "true") if len(parts) > 1 else False
            rec["container_restarts"] = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
        elif ln.startswith("VIS "):
            parts = ln.split()
            rec["vision_running"] = (parts[1].lower() == "true") if len(parts) > 1 else False
            rec["vision_restarts"] = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
    if prom_part.strip():
        prom = _parse_tf_prom_metrics(prom_part)
        rec["prom_raw"] = prom
        rec["kv_cache_pct"] = round(prom.get("tensorfold:kv_cache_usage_ratio", 0.0) * 100.0, 2)
        rec["reqs_running"] = int(prom.get("tensorfold:requests_running", 0.0))
        rec["malformed_tools"] = int(prom.get("tensorfold:kept_tool_calls_malformed_total", 0.0))
        rec["request_failures"] = int(prom.get("tensorfold:request_failures_total", 0.0))
    return rec


async def _probe_node(
    ssh_host: str,
    container_name: str,
    api_port: int | None,
    vision_container: str | None = None,
) -> dict[str, Any]:
    cmd = (
        "nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.current.graphics,pstate "
        "--format=csv,noheader,nounits | head -n 1 | sed 's/^/GPU /'; "
        "awk '/MemAvailable:/{ma=$2} /SwapTotal:/{st=$2} /SwapFree:/{sf=$2} END{printf \"MEM %s %s\\n\", ma, (st-sf)}' /proc/meminfo; "
        "awk '{printf \"NVME %s %s\\n\", $1, $3}' /sys/block/nvme0n1/stat 2>/dev/null || echo 'NVME 0 0'; "
        f"docker inspect -f 'CONT {{{{.State.Running}}}} {{{{.RestartCount}}}}' {container_name} 2>/dev/null || echo 'CONT false 0'; "
    )
    if vision_container:
        cmd += f"docker inspect -f 'VIS {{{{.State.Running}}}} {{{{.RestartCount}}}}' {vision_container} 2>/dev/null || echo 'VIS false 0'; "
    if api_port is not None:
        cmd += f"echo '---PROM---'; curl -s --max-time 4 http://127.0.0.1:{api_port}/metrics || true"
    out = await _run_ssh(ssh_host, cmd, timeout=12.0)
    return _parse_node_probe(out)


class DualNodeTensorFoldSidecar:
    """Continuous 15s dual-node SSH monitor polling asus (Rank 0) + msi (Rank 1 + vision)."""

    def __init__(
        self,
        rank0_ssh: str,
        rank1_ssh: str,
        container_name: str,
        vision_container: str,
        api_port: int,
        run_dir: Path,
        ground_truths: list[dict[str, Any]],
        run_meta: dict[str, Any],
        poll_interval_s: float = 15.0,
        report_interval_s: float = 60.0,
    ):
        self.rank0_ssh = rank0_ssh
        self.rank1_ssh = rank1_ssh
        self.container_name = container_name
        self.vision_container = vision_container
        self.api_port = api_port
        self.run_dir = run_dir
        self.ground_truths = ground_truths
        self.run_meta = run_meta
        self.poll_interval_s = poll_interval_s
        self.report_interval_s = report_interval_s
        self.telemetry_path = run_dir / "telemetry_dual_node.jsonl"
        self.samples: list[dict[str, Any]] = []
        self.engine_alerts: list[str] = []
        self.t0 = time.perf_counter()
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._last_report_t = 0.0
        self._poll_idx = 0

    async def _sample_once(self) -> None:
        self._poll_idx += 1
        elapsed_s = round(time.perf_counter() - self.t0, 2)
        rec: dict[str, Any] = {
            "elapsed_s": elapsed_s,
            "ts_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        r0_res, r1_res = await asyncio.gather(
            _probe_node(self.rank0_ssh, self.container_name, self.api_port, None),
            _probe_node(self.rank1_ssh, self.container_name, None, self.vision_container),
            return_exceptions=True,
        )
        if isinstance(r0_res, dict):
            rec["asus"] = r0_res
            if "prom_raw" in r0_res:
                rec["prom_raw"] = r0_res["prom_raw"]
                rec["kv_cache_pct"] = r0_res.get("kv_cache_pct")
                rec["reqs_running"] = r0_res.get("reqs_running")
                rec["malformed_tools"] = r0_res.get("malformed_tools")
                rec["request_failures"] = r0_res.get("request_failures")
        else:
            rec["asus_error"] = str(r0_res)

        if isinstance(r1_res, dict):
            rec["msi"] = r1_res
        else:
            rec["msi_error"] = str(r1_res)

        self.samples.append(rec)
        with self.telemetry_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        if self._poll_idx % 4 == 0:
            await self._poll_logs(elapsed_s)

    async def _poll_logs(self, elapsed_s: float) -> None:
        log_cmd = (
            f"docker logs --since 75s {self.container_name} 2>&1 "
            "| grep -E 'panic:|CUDA error|out of memory|FATAL|segfault|error\\.Cuda|roce fallback' "
            "| grep -viE 'fallback=error|no fallback|zero silent fallback' | head -n 5 || true"
        )
        for node_name, host in (("asus", self.rank0_ssh), ("msi", self.rank1_ssh)):
            try:
                alerts = await _run_ssh(host, log_cmd, timeout=8.0)
                if alerts.strip():
                    for al in alerts.splitlines():
                        entry = f"[{elapsed_s:.0f}s][{node_name}] {al.strip()[:220]}"
                        if entry not in self.engine_alerts:
                            self.engine_alerts.append(entry)
            except Exception as exc:
                self.engine_alerts.append(f"[{elapsed_s:.0f}s][{node_name}] watchdog_ssh_err: {exc}")

    async def _loop(self) -> None:
        while not self._stop.is_set():
            await self._sample_once()
            now = time.perf_counter()
            if now - self._last_report_t >= self.report_interval_s:
                self._last_report_t = now
                await asyncio.to_thread(
                    write_checkpoint_files,
                    self.run_dir,
                    self.run_meta,
                    self.ground_truths,
                    self.samples,
                    self.engine_alerts,
                    None,
                    False,
                )
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.poll_interval_s)
            except asyncio.TimeoutError:
                pass

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            await self._task
        await self._sample_once()
        await self._poll_logs(round(time.perf_counter() - self.t0, 2))


def _read_worker_turn_logs(run_dir: Path, worker_id: int) -> list[dict[str, Any]]:
    p = run_dir / "logs" / f"worker_{worker_id}_turns.jsonl"
    if not p.is_file():
        return []
    turns = []
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            turns.append(json.loads(ln))
        except json.JSONDecodeError:
            pass
    return turns


def _summarize_node(samples: list[dict[str, Any]], node_key: str) -> dict[str, Any]:
    node_s = [s[node_key] for s in samples if isinstance(s.get(node_key), dict)]
    if not node_s:
        return {}
    mems = [n["mem_avail_gib"] for n in node_s if n.get("mem_avail_gib") is not None]
    swaps = [n["swap_used_mib"] for n in node_s if n.get("swap_used_mib") is not None]
    temps = [n["temp_c"] for n in node_s if n.get("temp_c") is not None]
    powers = [n["power_w"] for n in node_s if n.get("power_w") is not None]
    clocks = [n["clock_mhz"] for n in node_s if n.get("clock_mhz") is not None]
    restarts = [n.get("container_restarts", 0) for n in node_s]
    running_all = all(bool(n.get("container_running", False)) for n in node_s)
    nvme_ios = [n["nvme_read_ios"] for n in node_s if n.get("nvme_read_ios") is not None]
    nvme_secs = [n["nvme_read_sectors"] for n in node_s if n.get("nvme_read_sectors") is not None]

    steady_drift_gib = 0.0
    if len(mems) >= 10:
        w = max(3, len(mems) // 6)
        early_med = percentile(mems[1 : 1 + w], 50) or mems[0]
        late_med = percentile(mems[-w:], 50) or mems[-1]
        steady_drift_gib = round(late_med - early_med, 3)

    swap_start = swaps[0] if swaps else 0.0
    swap_max = max(swaps) if swaps else 0.0
    swap_end = swaps[-1] if swaps else 0.0

    out = {
        "samples": len(node_s),
        "container_running_all_polls": running_all,
        "container_restarts_max": max(restarts) if restarts else 0,
        "mem_avail_start_gib": mems[0] if mems else None,
        "mem_avail_min_gib": min(mems) if mems else None,
        "mem_avail_max_gib": max(mems) if mems else None,
        "mem_avail_end_gib": mems[-1] if mems else None,
        "mem_steady_drift_gib": steady_drift_gib,
        "swap_start_mib": swap_start,
        "swap_max_mib": swap_max,
        "swap_end_mib": swap_end,
        "swap_growth_mib": round(max(0.0, swap_max - swap_start), 2),
        "swap_net_delta_mib": round(swap_end - swap_start, 2),
        "gpu_temp_max_c": max(temps) if temps else None,
        "gpu_temp_avg_c": round(sum(temps) / len(temps), 1) if temps else None,
        "gpu_power_avg_w": round(sum(powers) / len(powers), 1) if powers else None,
        "gpu_power_max_w": round(max(powers), 1) if powers else None,
        "gpu_clock_median_mhz": round(percentile(clocks, 50) or 0.0, 0) if clocks else None,
        "nvme_read_ios_delta": (nvme_ios[-1] - nvme_ios[0]) if len(nvme_ios) >= 2 else 0,
        "nvme_read_mib_delta": round(((nvme_secs[-1] - nvme_secs[0]) * 512.0) / (1024 * 1024), 2)
        if len(nvme_secs) >= 2
        else 0.0,
    }
    if any("vision_running" in n for n in node_s):
        out["vision_running_all_polls"] = all(bool(n.get("vision_running", False)) for n in node_s)
        out["vision_restarts_max"] = max(n.get("vision_restarts", 0) for n in node_s)
    return out


def _summarize_tf_prom(samples: list[dict[str, Any]]) -> dict[str, Any]:
    prom_s = [s for s in samples if isinstance(s.get("prom_raw"), dict) and s["prom_raw"]]
    if not prom_s:
        return {}
    kvs = [s["kv_cache_pct"] for s in prom_s if s.get("kv_cache_pct") is not None]
    p_first = prom_s[0]["prom_raw"]
    p_last = prom_s[-1]["prom_raw"]
    d_dtoks = p_last.get("tensorfold:mtp_drafted_total", 0.0) - p_first.get("tensorfold:mtp_drafted_total", 0.0)
    d_atoks = p_last.get("tensorfold:mtp_accepted_total", 0.0) - p_first.get("tensorfold:mtp_accepted_total", 0.0)
    d_ptoks = p_last.get("tensorfold:prompt_tokens_total", 0.0) - p_first.get("tensorfold:prompt_tokens_total", 0.0)
    d_ctoks = p_last.get("tensorfold:prompt_tokens_cached_total", 0.0) - p_first.get("tensorfold:prompt_tokens_cached_total", 0.0)
    d_malformed = p_last.get("tensorfold:kept_tool_calls_malformed_total", 0.0) - p_first.get("tensorfold:kept_tool_calls_malformed_total", 0.0)
    d_failures = p_last.get("tensorfold:request_failures_total", 0.0) - p_first.get("tensorfold:request_failures_total", 0.0)
    return {
        "kv_cache_avg_pct": round(sum(kvs) / len(kvs), 2) if kvs else None,
        "kv_cache_peak_pct": max(kvs) if kvs else None,
        "dspark_draft_tokens_delta": int(round(d_dtoks)),
        "dspark_accepted_tokens_delta": int(round(d_atoks)),
        "dspark_accept_rate_pct": round((d_atoks / d_dtoks) * 100.0, 2) if d_dtoks > 0 else None,
        "prompt_tokens_delta": int(round(d_ptoks)),
        "prompt_tokens_cached_delta": int(round(d_ctoks)),
        "prefix_cache_hit_pct": round((d_ctoks / d_ptoks) * 100.0, 2) if d_ptoks > 0 else None,
        "kept_tool_calls_malformed_delta": int(round(d_malformed)),
        "request_failures_delta": int(round(d_failures)),
    }


def _build_timeline(all_events: list[dict[str, Any]], samples: list[dict[str, Any]], bucket_s: float = 600.0) -> list[dict[str, Any]]:
    max_t = 0.0
    for ev in all_events:
        if ev.get("event") == "turn":
            max_t = max(max_t, float(ev.get("elapsed_s", 0.0)))
    for s in samples:
        max_t = max(max_t, float(s.get("elapsed_s", 0.0)))
    if max_t <= 0:
        return []
    n_buckets = max(1, int(max_t // bucket_s) + 1)
    rows: list[dict[str, Any]] = []
    for b in range(n_buckets):
        lo, hi = b * bucket_s, (b + 1) * bucket_s
        b_turns = [t for t in all_events if t.get("event") == "turn" and lo <= float(t.get("elapsed_s", 0.0)) < hi and t.get("ok")]
        b_samps = [s for s in samples if lo <= float(s.get("elapsed_s", 0.0)) < hi]
        if not b_turns and not b_samps:
            continue
        decodes = [t["decode_tok_s"] for t in b_turns if t.get("decode_tok_s", 0) > 0]
        itls = [t["itl_p95_ms"] for t in b_turns if t.get("itl_p95_ms") is not None]
        ptoks = [t["prompt_tokens"] for t in b_turns if t.get("prompt_tokens", 0) > 0]
        tc_turns = [t for t in b_turns if t.get("tool_call_valid") is not None]
        tc_ok = sum(1 for t in tc_turns if t.get("tool_call_valid"))

        dspark_alpha = None
        prom_b = [s for s in b_samps if isinstance(s.get("prom_raw"), dict) and s["prom_raw"]]
        if len(prom_b) >= 2:
            pf, pl = prom_b[0]["prom_raw"], prom_b[-1]["prom_raw"]
            dtoks = pl.get("tensorfold:mtp_drafted_total", 0.0) - pf.get("tensorfold:mtp_drafted_total", 0.0)
            atoks = pl.get("tensorfold:mtp_accepted_total", 0.0) - pf.get("tensorfold:mtp_accepted_total", 0.0)
            if dtoks > 0:
                dspark_alpha = round((atoks / dtoks) * 100.0, 2)

        asus_mems = [s["asus"]["mem_avail_gib"] for s in b_samps if isinstance(s.get("asus"), dict) and s["asus"].get("mem_avail_gib") is not None]
        msi_mems = [s["msi"]["mem_avail_gib"] for s in b_samps if isinstance(s.get("msi"), dict) and s["msi"].get("mem_avail_gib") is not None]
        asus_sw = [s["asus"]["swap_used_mib"] for s in b_samps if isinstance(s.get("asus"), dict) and s["asus"].get("swap_used_mib") is not None]
        msi_sw = [s["msi"]["swap_used_mib"] for s in b_samps if isinstance(s.get("msi"), dict) and s["msi"].get("swap_used_mib") is not None]
        kvs = [s["kv_cache_pct"] for s in b_samps if s.get("kv_cache_pct") is not None]

        rows.append(
            {
                "window": f"{int(lo // 60):02d}m-{int(hi // 60):02d}m",
                "turns": len(b_turns),
                "avg_ctx_tok": int(round(sum(ptoks) / len(ptoks))) if ptoks else 0,
                "per_agent_decode_tok_s": round(sum(decodes) / len(decodes), 2) if decodes else 0.0,
                "itl_p95_med_ms": round(percentile(itls, 50) or 0.0, 2) if itls else None,
                "tool_valid_pct": round((tc_ok / len(tc_turns)) * 100.0, 2) if tc_turns else 100.0,
                "dspark_alpha_pct": dspark_alpha,
                "kv_peak_pct": max(kvs) if kvs else None,
                "asus_mem_min_gib": min(asus_mems) if asus_mems else None,
                "msi_mem_min_gib": min(msi_mems) if msi_mems else None,
                "asus_swap_max_mib": max(asus_sw) if asus_sw else None,
                "msi_swap_max_mib": max(msi_sw) if msi_sw else None,
            }
        )
    return rows


def write_checkpoint_files(
    run_dir: Path,
    run_meta: dict[str, Any],
    ground_truths: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    engine_alerts: list[str],
    worker_results: list[dict[str, Any]] | None,
    is_final: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    elapsed_wall_s = round(time.perf_counter() - run_meta["t0_perf"], 1)
    oracle_evals = [
        evaluate_worker_workspace(gt, run_full_subprocess_checks=is_final)
        for gt in ground_truths
    ]

    all_events: list[dict[str, Any]] = []
    worker_live_stats: list[dict[str, Any]] = []
    tot_tc_turns = 0
    tot_tc_valid = 0
    tot_tc_non_trunc_turns = 0
    tot_tc_non_trunc_valid = 0
    tot_tc_truncated_turns = 0
    tot_http_errors = 0
    per_worker_dsml: list[dict[str, Any]] = []

    for idx, gt in enumerate(ground_truths):
        wid = gt["worker_id"]
        ev_list = _read_worker_turn_logs(run_dir, wid)
        all_events.extend(ev_list)
        t_only = [e for e in ev_list if e.get("event") == "turn"]
        comp_only = [e for e in ev_list if e.get("event") == "compaction"]
        err_turns = [e for e in t_only if not e.get("ok")]
        tot_http_errors += len(err_turns)

        tc_turns = [e for e in t_only if e.get("tool_call_valid") is not None]
        tc_valid = sum(1 for e in tc_turns if e.get("tool_call_valid"))
        tc_non_trunc = [e for e in tc_turns if e.get("finish_reason") != "length"]
        tc_non_trunc_valid = sum(1 for e in tc_non_trunc if e.get("tool_call_valid"))
        tc_trunc = [e for e in tc_turns if e.get("finish_reason") == "length"]

        tot_tc_turns += len(tc_turns)
        tot_tc_valid += tc_valid
        tot_tc_non_trunc_turns += len(tc_non_trunc)
        tot_tc_non_trunc_valid += tc_non_trunc_valid
        tot_tc_truncated_turns += len(tc_trunc)

        decodes = [e["decode_tok_s"] for e in t_only if e.get("decode_tok_s", 0) > 0]
        out_toks = sum(int(e.get("completion_tokens", 0)) for e in t_only)
        in_toks = sum(int(e.get("prompt_tokens", 0)) for e in t_only)
        last_ctx = t_only[-1].get("prompt_tokens", 0) if t_only else 0
        w_final = next((w for w in (worker_results or []) if w["worker_id"] == wid), None)

        per_worker_dsml.append(
            {
                "worker_id": wid,
                "track": gt["track"],
                "tool_call_turns_total": len(tc_turns),
                "tool_call_valid_total": tc_valid,
                "non_truncated_tool_turns": len(tc_non_trunc),
                "non_truncated_tool_valid": tc_non_trunc_valid,
                "truncated_length_tool_turns": len(tc_trunc),
                "non_truncated_valid_pct": round((tc_non_trunc_valid / len(tc_non_trunc)) * 100.0, 3) if tc_non_trunc else 100.0,
            }
        )

        worker_live_stats.append(
            {
                "worker_id": wid,
                "track": gt["track"],
                "turns": len(t_only),
                "http_errors": len(err_turns),
                "compactions": len(comp_only),
                "last_ctx_tokens": last_ctx,
                "total_in_tokens": in_toks,
                "total_out_tokens": out_toks,
                "mean_decode_tok_s": round(sum(decodes) / len(decodes), 2) if decodes else 0.0,
                "tool_call_turns": len(tc_turns),
                "tool_valid_turns": tc_valid,
                "tool_valid_pct": round((tc_valid / len(tc_turns)) * 100.0, 2) if tc_turns else 100.0,
                "non_truncated_tool_valid_pct": round((tc_non_trunc_valid / len(tc_non_trunc)) * 100.0, 2) if tc_non_trunc else 100.0,
                "early_stop_nudges": w_final["early_stop_nudges"] if w_final else sum(
                    1 for e in t_only if e.get("ok") and not e.get("tool_names")
                ),
                "finished_cleanly": w_final["finished_cleanly"] if w_final else False,
                "oracle": oracle_evals[idx],
            }
        )

    asus_sum = _summarize_node(samples, "asus")
    msi_sum = _summarize_node(samples, "msi")
    prom_sum = _summarize_tf_prom(samples)
    timeline_rows = _build_timeline(all_events, samples, bucket_s=600.0 if elapsed_wall_s >= 900 else 120.0)

    tot_committed = sum(w["oracle"]["items_committed"] for w in worker_live_stats)
    tot_target = sum(w["oracle"]["items_target"] for w in worker_live_stats)
    tot_out_toks = sum(w["total_out_tokens"] for w in worker_live_stats)
    tot_turns = sum(w["turns"] for w in worker_live_stats)
    global_tool_valid_pct = round((tot_tc_valid / tot_tc_turns) * 100.0, 3) if tot_tc_turns else 100.0
    non_trunc_tool_valid_pct = round((tot_tc_non_trunc_valid / tot_tc_non_trunc_turns) * 100.0, 3) if tot_tc_non_trunc_turns else 100.0
    avg_compliance = round(
        sum(w["oracle"]["compliance_score_pct"] for w in worker_live_stats) / len(worker_live_stats), 2
    ) if worker_live_stats else 0.0
    total_violations = sum(len(w["oracle"]["violations"]) for w in worker_live_stats)
    all_finished_early = all(w["finished_cleanly"] for w in worker_live_stats) and (tot_committed == tot_target)

    gates = {
        "items_committed_gt_84": tot_committed > 84,
        "oracle_compliance_100pct": avg_compliance == 100.0 and total_violations == 0,
        "non_truncated_dsml_json_100pct": non_trunc_tool_valid_pct == 100.0 and tot_tc_non_trunc_turns > 0,
        "asus_zero_progressive_swap": asus_sum.get("swap_growth_mib", 999.0) == 0.0,
        "msi_zero_progressive_swap": msi_sum.get("swap_growth_mib", 999.0) == 0.0,
        "asus_gpu_temp_lt_78c": (asus_sum.get("gpu_temp_max_c") or 0.0) < 78.0,
        "msi_gpu_temp_lt_78c": (msi_sum.get("gpu_temp_max_c") or 0.0) < 78.0,
        "zero_container_crashes_or_restarts": (
            asus_sum.get("container_running_all_polls", False)
            and msi_sum.get("container_running_all_polls", False)
            and asus_sum.get("container_restarts_max", 0) == 0
            and msi_sum.get("container_restarts_max", 0) == 0
            and msi_sum.get("vision_running_all_polls", True)
            and msi_sum.get("vision_restarts_max", 0) == 0
        ),
        "zero_engine_watchdog_alerts": len(engine_alerts) == 0,
        "zero_http_turn_errors": tot_http_errors == 0 and prom_sum.get("request_failures_delta", 0) == 0,
        "duration_ge_45m_or_100pct_completed": (elapsed_wall_s >= 45.0 * 60.0) or all_finished_early,
    }
    gates["all_certification_gates_passed"] = all(gates.values())

    status_payload = {
        "task": "S3-4",
        "state": "COMPLETED" if is_final else "RUNNING",
        "run_name": run_meta["run_name"],
        "endpoint": run_meta["base_url"],
        "model_id": run_meta["model_id"],
        "started_utc": run_meta["started_utc"],
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_wall_s": elapsed_wall_s,
        "elapsed_min": round(elapsed_wall_s / 60.0, 2),
        "pre_soak_payload_check": run_meta.get("pre_soak_payload_check"),
        "overall_items_committed": tot_committed,
        "overall_items_target": tot_target,
        "total_llm_turns": tot_turns,
        "total_tool_call_turns": tot_tc_turns,
        "total_tool_valid_turns": tot_tc_valid,
        "global_tool_valid_pct": global_tool_valid_pct,
        "non_truncated_tool_call_turns": tot_tc_non_trunc_turns,
        "non_truncated_tool_valid_turns": tot_tc_non_trunc_valid,
        "non_truncated_tool_valid_pct": non_trunc_tool_valid_pct,
        "truncated_length_tool_turns": tot_tc_truncated_turns,
        "total_http_errors": tot_http_errors,
        "total_output_tokens": tot_out_toks,
        "sustained_agg_output_tok_s": round(tot_out_toks / elapsed_wall_s, 2) if elapsed_wall_s > 0 else 0.0,
        "mean_oracle_compliance_pct": avg_compliance,
        "total_oracle_violations": total_violations,
        "engine_watchdog_alerts": engine_alerts,
        "telemetry_asus": asus_sum,
        "telemetry_msi": msi_sum,
        "tensorfold_metrics": prom_sum,
        "certification_gates": gates,
        "workers": worker_live_stats,
        "timeline": timeline_rows,
    }

    dsml_audit = {
        "task": "S3-4-dsml-audit",
        "updated_utc": status_payload["updated_utc"],
        "total_tool_call_turns": tot_tc_turns,
        "total_tool_valid_turns": tot_tc_valid,
        "global_tool_valid_pct": global_tool_valid_pct,
        "non_truncated_tool_call_turns": tot_tc_non_trunc_turns,
        "non_truncated_tool_valid_turns": tot_tc_non_trunc_valid,
        "non_truncated_tool_valid_pct": non_trunc_tool_valid_pct,
        "truncated_length_tool_turns": tot_tc_truncated_turns,
        "server_kept_tool_calls_malformed_delta": prom_sum.get("kept_tool_calls_malformed_delta", 0),
        "per_worker": per_worker_dsml,
        "gate_100pct_non_truncated_passed": non_trunc_tool_valid_pct == 100.0 and tot_tc_non_trunc_turns > 0,
    }

    (run_dir / "status.json").write_text(json.dumps(status_payload, indent=2) + "\n")
    (run_dir / "dsml_audit.json").write_text(json.dumps(dsml_audit, indent=2) + "\n")
    return status_payload, dsml_audit


async def run_pre_soak_payload_check(
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
) -> dict[str, Any]:
    """Turn-0 verification of exact bench/soak/agent_loop.py payload on TensorFold-Surgical."""
    w_no_think = await _stream_agent_turn(
        client,
        base_url,
        model_id,
        [{"role": "user", "content": "Reply with the single word READY."}],
        max_tokens=32,
        temperature=0.0,
        seed=42,
        tools=None,
        enable_thinking=False,
        timeout_s=120.0,
    )
    w_think_tool = await _stream_agent_turn(
        client,
        base_url,
        model_id,
        [
            {"role": "system", "content": "You are an autonomous SWE agent. Reason step by step before calling tools."},
            {"role": "user", "content": "Step by step, compute 17 * 23, then inspect the root directory '.' using the `list_dir` tool."},
        ],
        max_tokens=1024,
        temperature=0.0,
        seed=42,
        tools=WORKER_TOOLS,
        enable_thinking=True,
        timeout_s=180.0,
    )
    tool_names = [tc["function"]["name"] for tc in (w_think_tool.tool_calls or [])]
    passed = bool(
        w_no_think.ok
        and w_think_tool.ok
        and len(w_think_tool.full_reasoning.strip()) > 0
        and bool(w_think_tool.tool_calls)
        and w_think_tool.tool_call_valid is True
        and "list_dir" in tool_names
    )
    return {
        "passed": passed,
        "no_think_warmup": {
            "ok": w_no_think.ok,
            "error": w_no_think.error,
            "content": w_no_think.full_content.strip()[:120],
            "e2e_ms": w_no_think.e2e_ms,
        },
        "think_plus_dsml_tool_turn0": {
            "ok": w_think_tool.ok,
            "error": w_think_tool.error,
            "prompt_tokens": w_think_tool.prompt_tokens,
            "completion_tokens": w_think_tool.completion_tokens,
            "reasoning_chars": len(w_think_tool.full_reasoning),
            "reasoning_preview": w_think_tool.full_reasoning.strip()[:160],
            "tool_names": tool_names,
            "tool_call_valid": w_think_tool.tool_call_valid,
            "tool_calls": w_think_tool.tool_calls,
            "ttft_ms": w_think_tool.ttft_ms,
            "decode_tok_s": w_think_tool.decode_tok_s,
            "finish_reason": w_think_tool.finish_reason,
        },
    }


async def main_async(args: argparse.Namespace) -> int:
    api_key = args.api_key or os.environ.get("DSV41_API_KEY") or "EMPTY"
    headers = {"Authorization": f"Bearer {api_key}"}
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)

    async with httpx.AsyncClient(headers=headers, limits=limits) as client:
        model_id, model_meta = await detect_model_info(client, args.url, args.model)
        print(f"[S3-SOAK] Connected to {args.url} -> model={model_id}", flush=True)

        precheck = await run_pre_soak_payload_check(client, args.url, model_id)
        print("[S3-SOAK] Pre-soak Turn-0 payload check:", json.dumps(precheck, indent=2), flush=True)
        if not precheck["passed"]:
            raise RuntimeError("Pre-soak Turn-0 payload check FAILED!")

        if args.precheck_only:
            return 0

        ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        run_name = f"{args.run_name}_{ts}"
        out_root = Path(args.out_dir).resolve()
        run_dir = out_root / run_name
        (run_dir / "workspaces").mkdir(parents=True, exist_ok=True)
        (run_dir / "ground_truth").mkdir(parents=True, exist_ok=True)
        (run_dir / "logs").mkdir(parents=True, exist_ok=True)

        latest_link = out_root / "latest"
        try:
            if latest_link.is_symlink() or latest_link.exists():
                latest_link.unlink()
            latest_link.symlink_to(run_dir.name)
        except OSError:
            pass

        ground_truths: list[dict[str, Any]] = []
        for wid in range(args.concurrency):
            slot = wid % 4
            if slot == 0:
                ws = run_dir / "workspaces" / f"worker_{wid}_typing"
                gt = generate_track_a_workspace(ws, worker_id=wid, num_items=args.items_per_worker, seed=args.seed)
            elif slot == 1:
                ws = run_dir / "workspaces" / f"worker_{wid}_etl"
                gt = generate_track_b_workspace(ws, worker_id=wid, num_items=args.items_per_worker, seed=args.seed)
            elif slot == 2:
                ws = run_dir / "workspaces" / f"worker_{wid}_doc_pdf"
                gt = generate_track_c_workspace(ws, worker_id=wid, num_items=args.items_per_worker, seed=args.seed)
            else:
                ws = run_dir / "workspaces" / f"worker_{wid}_ops_forensics"
                gt = generate_track_d_workspace(ws, worker_id=wid, num_items=args.items_per_worker, seed=args.seed)
            (run_dir / "ground_truth" / f"worker_{wid}.json").write_text(json.dumps(gt, indent=2) + "\n")
            ground_truths.append(gt)

        max_wall_s = float(args.max_wall_minutes) * 60.0
        print(
            f"[S3-SOAK START] run={run_name} | c={args.concurrency} | items/worker={args.items_per_worker} | "
            f"compact={args.compact_tokens} | max_wall={args.max_wall_minutes:.1f} min | dir={run_dir}",
            flush=True,
        )

        run_meta = {
            "run_name": run_name,
            "base_url": args.url,
            "model_id": model_id,
            "model_meta": model_meta,
            "pre_soak_payload_check": precheck,
            "started_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "t0_perf": time.perf_counter(),
        }

        monitor = DualNodeTensorFoldSidecar(
            rank0_ssh=args.rank0_ssh,
            rank1_ssh=args.rank1_ssh,
            container_name=args.container,
            vision_container=args.vision_container,
            api_port=args.api_port,
            run_dir=run_dir,
            ground_truths=ground_truths,
            run_meta=run_meta,
            poll_interval_s=args.poll_interval,
            report_interval_s=60.0,
        )
        monitor.start()

        worker_coros = [
            run_autonomous_worker(
                worker_id=gt["worker_id"],
                track=gt["track"],
                ws_dir=Path(gt["workspace"]),
                num_items=args.items_per_worker,
                client=client,
                base_url=args.url,
                model_id=model_id,
                log_path=run_dir / "logs" / f"worker_{gt['worker_id']}_turns.jsonl",
                max_turns=args.max_turns,
                max_wall_s=max_wall_s,
                compact_trigger_tokens=args.compact_tokens,
                temperature=args.temperature,
                enable_thinking=not args.no_thinking,
            )
            for gt in ground_truths
        ]
        worker_results = await asyncio.gather(*worker_coros)
        await monitor.stop()

    final_status, dsml_audit = write_checkpoint_files(
        run_dir=run_dir,
        run_meta=run_meta,
        ground_truths=ground_truths,
        samples=monitor.samples,
        engine_alerts=monitor.engine_alerts,
        worker_results=list(worker_results),
        is_final=True,
    )

    if args.receipt_dir:
        rdir = Path(args.receipt_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        out_receipt = rdir / "s3_4_golden_soak_summary.json"
        out_dsml = rdir / "s3_4_dsml_tool_audit.json"
        out_receipt.write_text(json.dumps(final_status, indent=2) + "\n")
        out_dsml.write_text(json.dumps(dsml_audit, indent=2) + "\n")
        print(
            f"[S3-SOAK COMPLETE] Receipts -> {out_receipt} ({out_receipt.stat().st_size} B), "
            f"{out_dsml} ({out_dsml.stat().st_size} B)",
            flush=True,
        )

    print(
        f"[S3-SOAK SUMMARY] elapsed={final_status['elapsed_min']} min | "
        f"turns={final_status['total_llm_turns']} | "
        f"non_trunc_dsml={final_status['non_truncated_tool_valid_pct']}% | "
        f"committed={final_status['overall_items_committed']}/{final_status['overall_items_target']} | "
        f"compliance={final_status['mean_oracle_compliance_pct']}% | "
        f"gates_all_passed={final_status['certification_gates']['all_certification_gates_passed']}",
        flush=True,
    )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="TensorFold-Surgical S3-4 Dual-Node c=4 Autonomous Agentic Soak")
    p.add_argument("--url", default="http://100.73.4.119:18402/v1")
    p.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    p.add_argument("--api-key", default=None)
    p.add_argument("--rank0-ssh", default="asus")
    p.add_argument("--rank1-ssh", default="msi")
    p.add_argument("--container", default="dsv41-tf")
    p.add_argument("--vision-container", default="dsv41-tf-vision")
    p.add_argument("--api-port", type=int, default=18402)
    p.add_argument("--run-name", default="dsv41_tf_s3_golden_soak")
    p.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "s3_golden_soak"))
    p.add_argument("--receipt-dir", default=str(REPO_ROOT / "dsv41-tensorfold-a" / "reports" / "receipts" / "s3"))
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--items-per-worker", type=int, default=25)
    p.add_argument("--compact-tokens", type=int, default=48000)
    p.add_argument("--max-turns", type=int, default=400)
    p.add_argument("--max-wall-minutes", type=float, default=50.0)
    p.add_argument("--poll-interval", type=float, default=15.0)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--precheck-only", action="store_true")
    args = p.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
