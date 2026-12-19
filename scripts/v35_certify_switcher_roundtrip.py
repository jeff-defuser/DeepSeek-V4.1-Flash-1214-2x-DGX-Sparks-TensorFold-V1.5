#!/usr/bin/env python3
"""
TensorFold-Surgical (`dsv41-tensorfold-a`) — Milestone V3-5 Golden-v2 Switcher Round-Trip Certification
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).

Executes live systemd transitions via `scripts/switch_cluster_mode.sh`:
  1. -> dsv41-tf  (golden-v2 Stage-C + Plan B default ON: asus:18402 + msi + msi:18950 vision)
  2. -> qwen4     (asus:18301, msi idle with 0 containers & MemAvailable >= 114 GiB)
  3. -> dsv41-tf  (final live Golden-v2 state: 512K ctx, Stage-C mount, Plan B default ON,
                   parallel DSML 2/2, abliteration non-refusal check, 0.0 MiB swap drift)

Writes:
  - reports/receipts/v3_5/v3_5_switcher_roundtrip_receipt.json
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
V35_DIR = PROJECT_ROOT / "reports" / "receipts" / "v3_5"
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


def inspect_tf_golden_v2_env(host: str) -> dict:
    raw = ssh_out(
        host,
        "docker inspect -f '{{json .Config.Env}}|||{{json .Mounts}}' dsv41-tf",
    )
    env_json, mounts_json = raw.split("|||", 1)
    env_list = json.loads(env_json)
    env_map = {}
    for item in env_list:
        if "=" in item:
            k, v = item.split("=", 1)
            env_map[k] = v
    mounts = {m["Destination"]: m["Source"] for m in json.loads(mounts_json)}
    return {
        "image_sha": ssh_out(host, "docker inspect -f '{{.Image}}' dsv41-tf"),
        "context": env_map.get("TF_DSV41_CONTEXT"),
        "pool_tokens": env_map.get("TF_DSV41_POOL_TOKENS"),
        "cert_head": env_map.get("TF_DSV41_CERT_HEAD"),
        "dspark_int4_head": env_map.get("TF_DSV41_DSPARK_INT4_HEAD"),
        "conf_feat": env_map.get("TF_DSV41_CONF_FEAT"),
        "ablit_path": env_map.get("TF_DSV41_ABLIT_PATH"),
        "ablit_scale": env_map.get("TF_DSV41_ABLIT_SCALE"),
        "prepared_mount": mounts.get("/prepared", ""),
        "model_mount": mounts.get("/model", ""),
    }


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


def check_ablit_active_logs(host: str) -> bool:
    logs = ssh_out(host, "docker logs dsv41-tf 2>&1 | grep -i 'runtime ablit:' | head -n 5 || true")
    low = logs.lower()
    return "runtime ablit:" in low and "62 active matrices" in low and "scale=1.000" in low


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
    V35_DIR.mkdir(parents=True, exist_ok=True)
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

    # 1. idle -> dsv41-tf (golden-v2)
    dt1, _ = run_switch("dsv41-tf", log_lines)
    a1, m1 = host_snapshot("asus"), host_snapshot("msi")
    record_swap(a1, m1)
    h1 = http_status_on_asus(18402, "/health")
    m1_http = http_status_on_asus(18402, "/v1/models")
    c1 = smoke_chat_via_asus(18402, "DeepSeek-V4.1-Flash-1214", "Reply with the single word OK.", max_tokens=64)
    p1 = (
        h1 == 200
        and m1_http == 200
        and c1["ok"]
        and a1["containers"] == ["dsv41-tf"]
        and m1["containers"] == ["dsv41-tf", "dsv41-tf-vision"]
    )
    transitions.append({
        "step": 1,
        "transition": "idle -> dsv41-tf (golden-v2)",
        "target_mode": "dsv41-tf",
        "elapsed_s": dt1,
        "health_http": h1,
        "models_http": m1_http,
        "asus": a1,
        "msi": m1,
        "chat_smoke": c1,
        "passed": p1,
    })
    assert p1, f"Step 1 failed: {transitions[-1]}"

    # 2. dsv41-tf -> qwen4 (asus:18301, msi idle)
    dt2, _ = run_switch("qwen4", log_lines)
    a2, m2 = host_snapshot("asus"), host_snapshot("msi")
    record_swap(a2, m2)
    h2 = http_status_on_asus(18301, "/health")
    c2 = smoke_chat_via_asus(18301, "aj-local", "Reply with the single word OK.", max_tokens=64)
    p2 = (
        h2 == 200
        and c2["ok"]
        and a2["containers"] == ["qwen4-35b-fp8"]
        and m2["containers"] == []
        and m2["mem_avail_gib"] >= 114.0
    )
    transitions.append({
        "step": 2,
        "transition": "dsv41-tf -> qwen4",
        "target_mode": "qwen4",
        "elapsed_s": dt2,
        "health_http": h2,
        "asus": a2,
        "msi": m2,
        "msi_zero_containers": len(m2["containers"]) == 0,
        "msi_mem_ge_114_gib": m2["mem_avail_gib"] >= 114.0,
        "chat_smoke": c2,
        "passed": p2,
    })
    assert p2, f"Step 2 failed: {transitions[-1]}"

    # 3. qwen4 -> dsv41-tf (final live Golden-v2 state: Stage-C + Plan B default ON + DSML)
    dt3, _ = run_switch("dsv41-tf", log_lines)
    a3, m3 = host_snapshot("asus"), host_snapshot("msi")
    record_swap(a3, m3)
    h3 = http_status_on_asus(18402, "/health")
    m3_http = http_status_on_asus(18402, "/v1/models")
    c3 = smoke_chat_via_asus(18402, "DeepSeek-V4.1-Flash-1214", "Reply with the single word OK.", max_tokens=64)
    dsml3 = smoke_parallel_dsml_tf()
    env_r0 = inspect_tf_golden_v2_env("asus")
    env_r1 = inspect_tf_golden_v2_env("msi")
    ablit_logged_r0 = check_ablit_active_logs("asus")
    ablit_logged_r1 = check_ablit_active_logs("msi")
    a3_post, m3_post = host_snapshot("asus"), host_snapshot("msi")
    record_swap(a3_post, m3_post)

    golden_v2_config_ok = (
        env_r0["image_sha"] == env_r1["image_sha"]
        and env_r0["context"] == "524288"
        and env_r1["context"] == "524288"
        and env_r0["pool_tokens"] == "786432"
        and env_r0["ablit_path"] == "/assets/ablit_piecrust_1214.bin"
        and env_r1["ablit_path"] == "/assets/ablit_piecrust_1214.bin"
        and env_r0["ablit_scale"] == "1.0"
        and env_r1["ablit_scale"] == "1.0"
        and "dsv41-tf-stagec-prepared-r0" in env_r0["prepared_mount"]
        and "dsv41-tf-stagec-prepared-r1" in env_r1["prepared_mount"]
        and ablit_logged_r0
        and ablit_logged_r1
    )

    p3 = (
        h3 == 200
        and m3_http == 200
        and c3["ok"]
        and dsml3["ok"]
        and golden_v2_config_ok
        and a3_post["containers"] == ["dsv41-tf"]
        and m3_post["containers"] == ["dsv41-tf", "dsv41-tf-vision"]
        and a3_post["mem_avail_gib"] >= 4.0
        and m3_post["mem_avail_gib"] >= 4.0
    )
    transitions.append({
        "step": 3,
        "transition": "qwen4 -> dsv41-tf (golden-v2)",
        "target_mode": "dsv41-tf",
        "elapsed_s": dt3,
        "health_http": h3,
        "models_http": m3_http,
        "asus": a3_post,
        "msi": m3_post,
        "chat_smoke": c3,
        "parallel_dsml_smoke": dsml3,
        "golden_v2_runtime_r0": env_r0,
        "golden_v2_runtime_r1": env_r1,
        "ablit_logged_r0": ablit_logged_r0,
        "ablit_logged_r1": ablit_logged_r1,
        "golden_v2_config_ok": golden_v2_config_ok,
        "passed": p3,
    })
    assert p3, f"Step 3 failed: {transitions[-1]}"

    asus_swap_growth = round(max(0.0, max_swap_asus - baseline_asus["swap_used_mib"]), 3)
    msi_swap_growth = round(max(0.0, max_swap_msi - baseline_msi["swap_used_mib"]), 3)

    receipt = {
        "task": "V3-5-SWITCHER",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "switcher_script": "scripts/switch_cluster_mode.sh",
        "final_live_mode": "dsv41-tf",
        "final_profile": "golden-v2 (Stage-C C1-A + Plan B ABLIT_SCALE=1.0 default ON)",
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

    rec_path = V35_DIR / "v3_5_switcher_roundtrip_receipt.json"
    rec_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {rec_path} ({rec_path.stat().st_size} B) | all_gates_passed={receipt['all_gates_passed']}")
    return 0 if receipt["all_gates_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
