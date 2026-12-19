#!/usr/bin/env python3
"""
TensorFold-Surgical (`dsv41-tensorfold-a`) — Milestone S4-4 4-Transition Switcher Certification
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).

Executes all 4 live transitions via `scripts/switch_cluster_mode.sh`:
  1. -> dsv41-v3  (asus:18401 + msi)
  2. -> dsv41-tf  (asus:18402 + msi + msi:18950 vision)
  3. -> qwen4     (asus:18301, msi idle with 0 containers & MemAvailable >= 114 GiB)
  4. -> dsv41-tf  (final live Golden state: asus:18402 + msi + vision + parallel DSML tool check)

Writes:
  - reports/receipts/s4/s4_4_switcher_roundtrip_receipt.json
  - reports/receipts/s4/s4_4_switcher_transitions.log
"""

from __future__ import annotations

import datetime
import json
import pathlib
import subprocess
import sys
import time
import urllib.request

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SWITCHER = PROJECT_ROOT / "scripts" / "switch_cluster_mode.sh"
S4_DIR = PROJECT_ROOT / "reports" / "receipts" / "s4"
ASUS_TS = "100.73.4.119"


def ssh_out(host: str, cmd: str, timeout: int = 60) -> str:
    return subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, cmd],
        text=True,
        timeout=timeout,
    ).strip()


def host_snapshot(host: str) -> dict:
    raw = ssh_out(
        host,
        "python3 -c 'import json, subprocess; "
        "ps=[x for x in subprocess.check_output([\"docker\",\"ps\",\"--format\",\"{{.Names}}\"],text=True).splitlines() if x]; "
        "mi={}; "
        "[mi.__setitem__(p[0].rstrip(\":\"),int(p[1])) for l in open(\"/proc/meminfo\") for p in [l.split()] if len(p)>=2 and p[0].rstrip(\":\") in (\"MemAvailable\",\"SwapTotal\",\"SwapFree\")]; "
        "print(json.dumps({\"containers\":sorted(ps),\"mem_avail_gib\":round(mi[\"MemAvailable\"]/1048576.0,3),\"swap_used_mib\":round((mi[\"SwapTotal\"]-mi[\"SwapFree\"])/1024.0,3)}))'",
    )
    return json.loads(raw)


def http_status_on_asus(port: int, path: str) -> int:
    out = ssh_out(
        "asus",
        f"curl -s -m 5 -o /dev/null -w '%{{http_code}}' http://127.0.0.1:{port}{path} || true",
    )
    return int(out) if out.isdigit() else 0


def smoke_chat_via_asus(port: int, model: str, prompt: str, max_tokens: int = 64) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    t0 = time.monotonic()
    raw = ssh_out(
        "asus",
        f"curl -sf --max-time 60 -H 'Content-Type: application/json' "
        f"-d {json.dumps(json.dumps(payload))} "
        f"http://127.0.0.1:{port}/v1/chat/completions",
        timeout=75,
    )
    dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
    obj = json.loads(raw)
    msg = obj["choices"][0]["message"]
    text = (msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    return {
        "ok": bool(text),
        "model_returned": obj.get("model"),
        "finish_reason": obj["choices"][0].get("finish_reason"),
        "completion_tokens": obj.get("usage", {}).get("completion_tokens"),
        "e2e_ms": dt_ms,
        "preview": text[:120],
    }


def smoke_parallel_dsml_tf() -> dict:
    payload = {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [
            {
                "role": "system",
                "content": "You are a precise assistant. When asked for multiple independent lookups, call all needed tools in parallel in one turn.",
            },
            {
                "role": "user",
                "content": "Call get_temp for Tokyo and get_temp for Zurich in parallel right now.",
            },
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_temp",
                    "description": "Get temperature in Celsius for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "max_tokens": 512,
        "temperature": 0.0,
    }
    t0 = time.monotonic()
    req = urllib.request.Request(
        f"http://{ASUS_TS}:18402/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
    msg = obj["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    parsed_cities = []
    valid_json_all = True
    for tc in tcs:
        try:
            args = json.loads(tc["function"]["arguments"])
            parsed_cities.append(args.get("city"))
        except (ValueError, KeyError, TypeError):
            valid_json_all = False
    return {
        "ok": len(tcs) == 2 and valid_json_all and {"Tokyo", "Zurich"} == set(parsed_cities),
        "tool_call_count": len(tcs),
        "valid_json_all": valid_json_all,
        "cities": parsed_cities,
        "finish_reason": obj["choices"][0].get("finish_reason"),
        "e2e_ms": dt_ms,
    }


def run_switch(mode: str, log_lines: list[str]) -> tuple[float, str]:
    t0 = time.monotonic()
    proc = subprocess.run(
        ["bash", str(SWITCHER), mode],
        capture_output=True,
        text=True,
        timeout=720,
    )
    dt = round(time.monotonic() - t0, 2)
    header = f"===== TRANSITION -> {mode} (elapsed={dt}s, rc={proc.returncode}) ====="
    log_lines.append(header)
    if proc.stdout:
        log_lines.append(proc.stdout.rstrip())
    if proc.stderr:
        log_lines.append("[stderr]\n" + proc.stderr.rstrip())
    print(header, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"switch_cluster_mode.sh {mode} failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return dt, proc.stdout


def main() -> int:
    S4_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    baseline_asus = host_snapshot("asus")
    baseline_msi = host_snapshot("msi")
    max_swap_asus = baseline_asus["swap_used_mib"]
    max_swap_msi = baseline_msi["swap_used_mib"]

    transitions: list[dict] = []

    def record_swap(a: dict, m: dict) -> None:
        nonlocal max_swap_asus, max_swap_msi
        if a["swap_used_mib"] > max_swap_asus:
            max_swap_asus = a["swap_used_mib"]
        if m["swap_used_mib"] > max_swap_msi:
            max_swap_msi = m["swap_used_mib"]

    # 1. -> dsv41-v3 (asus:18401)
    dt1, _ = run_switch("dsv41-v3", log_lines)
    a1, m1 = host_snapshot("asus"), host_snapshot("msi")
    record_swap(a1, m1)
    h1 = http_status_on_asus(18401, "/health")
    c1 = smoke_chat_via_asus(18401, "DeepSeek-V4.1-Flash-1214", "Reply with the single word OK.", max_tokens=64)
    p1 = (
        h1 == 200
        and c1["ok"]
        and a1["containers"] == ["dsv41-surgical-v3"]
        and m1["containers"] == ["dsv41-surgical-v3"]
    )
    transitions.append({
        "step": 1,
        "transition": "idle -> dsv41-v3",
        "target_mode": "dsv41-v3",
        "elapsed_s": dt1,
        "health_http": h1,
        "asus": a1,
        "msi": m1,
        "chat_smoke": c1,
        "passed": p1,
    })
    assert p1, f"Step 1 failed: {transitions[-1]}"

    # 2. dsv41-v3 -> dsv41-tf (asus:18402)
    dt2, _ = run_switch("dsv41-tf", log_lines)
    a2, m2 = host_snapshot("asus"), host_snapshot("msi")
    record_swap(a2, m2)
    h2 = http_status_on_asus(18402, "/health")
    m2_http = http_status_on_asus(18402, "/v1/models")
    c2 = smoke_chat_via_asus(18402, "DeepSeek-V4.1-Flash-1214", "Reply with the single word OK.", max_tokens=64)
    p2 = (
        h2 == 200
        and m2_http == 200
        and c2["ok"]
        and a2["containers"] == ["dsv41-tf"]
        and m2["containers"] == ["dsv41-tf", "dsv41-tf-vision"]
    )
    transitions.append({
        "step": 2,
        "transition": "dsv41-v3 -> dsv41-tf",
        "target_mode": "dsv41-tf",
        "elapsed_s": dt2,
        "health_http": h2,
        "models_http": m2_http,
        "asus": a2,
        "msi": m2,
        "chat_smoke": c2,
        "passed": p2,
    })
    assert p2, f"Step 2 failed: {transitions[-1]}"

    # 3. dsv41-tf -> qwen4 (asus:18301, msi idle)
    dt3, _ = run_switch("qwen4", log_lines)
    a3, m3 = host_snapshot("asus"), host_snapshot("msi")
    record_swap(a3, m3)
    h3 = http_status_on_asus(18301, "/health")
    c3 = smoke_chat_via_asus(18301, "aj-local", "Reply with the single word OK.", max_tokens=64)
    p3 = (
        h3 == 200
        and c3["ok"]
        and a3["containers"] == ["qwen4-35b-fp8"]
        and m3["containers"] == []
        and m3["mem_avail_gib"] >= 114.0
    )
    transitions.append({
        "step": 3,
        "transition": "dsv41-tf -> qwen4",
        "target_mode": "qwen4",
        "elapsed_s": dt3,
        "health_http": h3,
        "asus": a3,
        "msi": m3,
        "msi_zero_containers": len(m3["containers"]) == 0,
        "msi_mem_ge_114_gib": m3["mem_avail_gib"] >= 114.0,
        "chat_smoke": c3,
        "passed": p3,
    })
    assert p3, f"Step 3 failed: {transitions[-1]}"

    # 4. qwen4 -> dsv41-tf (final live Golden state: asus:18402 + msi + vision + parallel DSML)
    dt4, _ = run_switch("dsv41-tf", log_lines)
    a4, m4 = host_snapshot("asus"), host_snapshot("msi")
    record_swap(a4, m4)
    h4 = http_status_on_asus(18402, "/health")
    m4_http = http_status_on_asus(18402, "/v1/models")
    c4 = smoke_chat_via_asus(18402, "DeepSeek-V4.1-Flash-1214", "Reply with the single word OK.", max_tokens=64)
    dsml4 = smoke_parallel_dsml_tf()
    a4_post, m4_post = host_snapshot("asus"), host_snapshot("msi")
    record_swap(a4_post, m4_post)
    p4 = (
        h4 == 200
        and m4_http == 200
        and c4["ok"]
        and dsml4["ok"]
        and a4_post["containers"] == ["dsv41-tf"]
        and m4_post["containers"] == ["dsv41-tf", "dsv41-tf-vision"]
        and a4_post["mem_avail_gib"] >= 4.0
        and m4_post["mem_avail_gib"] >= 4.0
    )
    transitions.append({
        "step": 4,
        "transition": "qwen4 -> dsv41-tf",
        "target_mode": "dsv41-tf",
        "elapsed_s": dt4,
        "health_http": h4,
        "models_http": m4_http,
        "asus": a4_post,
        "msi": m4_post,
        "chat_smoke": c4,
        "parallel_dsml_smoke": dsml4,
        "passed": p4,
    })
    assert p4, f"Step 4 failed: {transitions[-1]}"

    asus_swap_growth = round(max(0.0, max_swap_asus - baseline_asus["swap_used_mib"]), 3)
    msi_swap_growth = round(max(0.0, max_swap_msi - baseline_msi["swap_used_mib"]), 3)

    receipt = {
        "task": "S4-4",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "switcher_script": "scripts/switch_cluster_mode.sh",
        "final_live_mode": "dsv41-tf",
        "baseline_before_transitions": {"asus": baseline_asus, "msi": baseline_msi},
        "transitions": transitions,
        "swap_drift_summary": {
            "asus_start_mib": baseline_asus["swap_used_mib"],
            "asus_max_mib": max_swap_asus,
            "asus_growth_mib": asus_swap_growth,
            "msi_start_mib": baseline_msi["swap_used_mib"],
            "msi_max_mib": max_swap_msi,
            "msi_growth_mib": msi_swap_growth,
            "zero_progressive_swap_drift": (asus_swap_growth == 0.0 and msi_swap_growth == 0.0),
        },
        "all_gates_passed": (
            all(t["passed"] for t in transitions)
            and asus_swap_growth == 0.0
            and msi_swap_growth == 0.0
        ),
    }

    log_path = S4_DIR / "s4_4_switcher_transitions.log"
    rec_path = S4_DIR / "s4_4_switcher_roundtrip_receipt.json"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    rec_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {rec_path} ({rec_path.stat().st_size} B) and {log_path} ({log_path.stat().st_size} B)")
    print(f"all_gates_passed={receipt['all_gates_passed']}")
    return 0 if receipt["all_gates_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
