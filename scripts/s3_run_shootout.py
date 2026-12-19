#!/usr/bin/env python3
"""
TensorFold-Surgical (`dsv41-tensorfold-a`) — Milestone S3 Shootout & Option-C Evaluator
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).

Subcommands:
  - sanity-logprobs : Verify /v1/models logprobs=true + 3-prompt /v1/completions top-20 logprobs sanity.
  - r1-kl           : Evaluate all teacher-forced R1 positions against Stage-B (944 pos, primary same-weights)
                      and Stage-A (941 pos, secondary pre-waterfill) via /v1/completions.
  - m6-battery      : Run unmodified 20-task hard multi-domain intelligence & wall-clock battery.
  - long-ctx        : Run 64K -> 128K -> 256K 3-needle recall + >=99% multi-turn prefix-reuse ladder
                      with continuous 2s dual-node telemetry.
  - decode-4cell    : Run 4-cell c=1 & c=4 decode matrix (prose/code x T=0.0/0.7, 512 tok) for Option C.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gzip
import json
import math
import pathlib
import random
import re
import subprocess
import sys
import threading
import time
from collections import defaultdict
from typing import Any

import httpx

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
REPO_ROOT = PROJECT_ROOT.parent

# Import S2 helpers for telemetry, /metrics parsing, and streaming chat
sys.path.insert(0, str(SCRIPT_DIR))
import s2_smoke_and_bench as s2  # noqa: E402

# Import unmodified M6-4 20-task battery and graders from Surgical V3
sys.path.insert(0, str(REPO_ROOT / "dsv41-surgical-v3" / "scripts"))
from m6_topk_intelligence_sweep import (  # noqa: E402
    build_20_tasks,
    extract_final_int,
    extract_python_code,
    grade_dsml_task,
    run_code_grader,
)

DEFAULT_BASE_URL = "http://100.73.4.119:18402"
DEFAULT_MODEL = "DeepSeek-V4.1-Flash-1214"
REFS_DIR = REPO_ROOT / "results" / "s3_eval_refs"
RECEIPT_DIR = PROJECT_ROOT / "reports" / "receipts" / "s3"


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def compute_kl_pair(
    top_ref: dict[str, float],
    top_cand: dict[str, float],
) -> tuple[float, float, bool]:
    """Exact top-20 KL(cand || ref), KL(ref || cand), top1_match formula from M5."""
    if not top_ref or not top_cand:
        return 0.0, 0.0, True

    top1_ref = max(top_ref.items(), key=lambda kv: kv[1])[0]
    top1_cand = max(top_cand.items(), key=lambda kv: kv[1])[0]
    top1_match = top1_ref == top1_cand

    pa_raw = {k: math.exp(v) for k, v in top_ref.items()}
    pb_raw = {k: math.exp(v) for k, v in top_cand.items()}
    sum_a = sum(pa_raw.values())
    sum_b = sum(pb_raw.values())
    min_a = min(pa_raw.values())
    min_b = min(pb_raw.values())

    union_keys = sorted(set(pa_raw.keys()) | set(pb_raw.keys()))
    miss_a = max(1, len(union_keys) - len(pa_raw))
    miss_b = max(1, len(union_keys) - len(pb_raw))

    rem_a = max(1e-12, 1.0 - min(sum_a, 1.0 - 1e-12))
    rem_b = max(1e-12, 1.0 - min(sum_b, 1.0 - 1e-12))
    floor_a = max(min(min_a * 0.5, rem_a / miss_a), 1e-12)
    floor_b = max(min(min_b * 0.5, rem_b / miss_b), 1e-12)

    qa = {k: pa_raw.get(k, floor_a) for k in union_keys}
    qb = {k: pb_raw.get(k, floor_b) for k in union_keys}
    za = sum(qa.values())
    zb = sum(qb.values())
    qa = {k: v / za for k, v in qa.items()}
    qb = {k: v / zb for k, v in qb.items()}

    kl_cand_ref = sum(qb[k] * math.log(qb[k] / qa[k]) for k in union_keys)
    kl_ref_cand = sum(qa[k] * math.log(qa[k] / qb[k]) for k in union_keys)
    return max(0.0, kl_cand_ref), max(0.0, kl_ref_cand), top1_match


def query_completion_logprobs(
    client: httpx.Client,
    base_url: str,
    model: str,
    prompt_ids: list[int],
    top_k: int = 20,
    timeout_s: float = 300.0,
) -> tuple[str, float, dict[str, float]]:
    """Query /v1/completions for 1 greedy token with top-k logprobs on exact token IDs."""
    r = client.post(
        f"{base_url}/v1/completions",
        json={
            "model": model,
            "prompt": prompt_ids,
            "max_tokens": 1,
            "temperature": 0.0,
            "ignore_eos": True,
            "logprobs": top_k,
        },
        timeout=httpx.Timeout(timeout_s, connect=30.0),
    )
    r.raise_for_status()
    data = r.json()
    ch = data["choices"][0]
    lp = ch["logprobs"]
    gen_tok = lp["tokens"][0]
    gen_lp = float(lp["token_logprobs"][0])
    raw_top = lp["top_logprobs"][0] or {}
    top_map = {str(k): float(v) for k, v in raw_top.items()}
    return gen_tok, gen_lp, top_map


def scrape_tf_metrics_summary(before: dict[str, float], after: dict[str, float]) -> dict[str, Any]:
    def delta(key: str) -> float:
        return round(after.get(key, 0.0) - before.get(key, 0.0), 4)

    drafted = delta("tensorfold:mtp_drafted_total")
    accepted = delta("tensorfold:mtp_accepted_total")
    alpha = round(accepted / drafted, 4) if drafted > 0 else None
    prompt_tot = delta("tensorfold:prompt_tokens_total")
    prompt_cached = delta("tensorfold:prompt_tokens_cached_total")
    malformed = delta("tensorfold:kept_tool_calls_malformed_total")
    kv_ratio = round(after.get("tensorfold:kv_cache_usage_ratio", 0.0), 6)
    return {
        "mtp_drafted_delta": drafted,
        "mtp_accepted_delta": accepted,
        "dspark_alpha": alpha,
        "prompt_tokens_delta": prompt_tot,
        "prompt_tokens_cached_delta": prompt_cached,
        "prompt_cache_hit_ratio": round(prompt_cached / prompt_tot, 4) if prompt_tot > 0 else 0.0,
        "kv_cache_usage_ratio_end": kv_ratio,
        "kept_tool_calls_malformed_delta": malformed,
    }


# ---------------------------------------------------------------------------
# Subcommand 1: sanity-logprobs
# ---------------------------------------------------------------------------
def cmd_sanity_logprobs(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url.rstrip("/")
    model = args.model
    prefixes = json.loads((REFS_DIR / "r1_tokenized_prefixes.json").read_text(encoding="utf-8"))
    stage_b_gz = json.loads(gzip.open(REFS_DIR / "r1_stage_b_dspark.json.gz", "rb").read().decode("utf-8"))

    with httpx.Client(timeout=httpx.Timeout(120.0, connect=30.0)) as client:
        models_resp = client.get(f"{base_url}/v1/models")
        models_resp.raise_for_status()
        models_data = models_resp.json()
        caps = (models_data.get("data") or [{}])[0].get("capabilities") or {}
        assert caps.get("logprobs") is True, f"/v1/models capabilities.logprobs is not True: {caps}"

        checks = []
        for idx in range(3):
            p_info = prefixes["stage_b"][idx]
            ref_step0 = stage_b_gz["records"][idx]["steps"][0]
            gen_tok, gen_lp, top_map = query_completion_logprobs(
                client, base_url, model, p_info["prompt_ids"], top_k=20
            )
            argmax_tok = max(top_map.items(), key=lambda kv: kv[1])[0]
            prob_sum = sum(math.exp(v) for v in top_map.values())
            assert argmax_tok == gen_tok, f"prompt {idx}: argmax {argmax_tok!r} != gen {gen_tok!r}"
            assert prob_sum <= 1.0001, f"prompt {idx}: sum(exp(top_logprobs))={prob_sum:.6f} > 1.0001"
            assert len(top_map) >= 15, f"prompt {idx}: too few top_logprobs ({len(top_map)})"
            checks.append(
                {
                    "id": p_info["id"],
                    "prompt_tokens": len(p_info["prompt_ids"]),
                    "gen_token": gen_tok,
                    "ref_stage_b_step0_token": ref_step0["token"],
                    "step0_matches_stage_b": gen_tok == ref_step0["token"],
                    "gen_logprob": round(gen_lp, 6),
                    "argmax_matches_gen": argmax_tok == gen_tok,
                    "top_k_returned": len(top_map),
                    "top_k_prob_sum": round(prob_sum, 6),
                }
            )
            print(
                f"[sanity-logprobs] {p_info['id']:16s} gen={gen_tok!r:10s} ref={ref_step0['token']!r:10s} "
                f"lp={gen_lp:.4f} sum_p={prob_sum:.6f} k={len(top_map)}"
            )

    out = {
        "timestamp_utc": utc_now(),
        "endpoint": f"{base_url}/v1",
        "model": model,
        "models_logprobs_capability": caps.get("logprobs"),
        "all_passed": True,
        "checks": checks,
    }
    if args.out_json:
        p = pathlib.Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2) + "\n")
    return out


# ---------------------------------------------------------------------------
# Subcommand 2: r1-kl (Teacher-Forced R1 Probe vs Stage-B & Stage-A)
# ---------------------------------------------------------------------------
def cmd_r1_kl(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url.rstrip("/")
    model = args.model
    t0 = time.monotonic()

    tok_data = json.loads((REFS_DIR / "r1_tokenized_prefixes.json").read_text(encoding="utf-8"))
    ref_b_raw = json.loads(gzip.open(REFS_DIR / "r1_stage_b_dspark.json.gz", "rb").read().decode("utf-8"))
    ref_a_raw = json.loads(gzip.open(REFS_DIR / "r1_stage_a_baseline.json.gz", "rb").read().decode("utf-8"))

    # Pre-flight prompt-0 alignment guard BEFORE running all positions
    p0_tok = tok_data["stage_b"][0]
    p0_ref = ref_b_raw["records"][0]
    assert len(p0_tok["prompt_ids"]) == int(p0_ref["prompt_tokens"]), "Prompt-0 token count mismatch!"
    with httpx.Client(timeout=httpx.Timeout(120.0, connect=30.0)) as client:
        gen0, lp0, top0 = query_completion_logprobs(client, base_url, model, p0_tok["prompt_ids"], top_k=20)
        assert gen0 == p0_ref["steps"][0]["token"], (
            f"Prompt-0 step-0 alignment mismatch! got={gen0!r} expected={p0_ref['steps'][0]['token']!r}"
        )
        print(
            f"[r1-kl] Alignment guard PASS: prompt0 len={len(p0_tok['prompt_ids'])} "
            f"step0={gen0!r} == Stage-B ({lp0:.4f})",
            flush=True,
        )

    # Thread-safe prefix cache so identical prefixes across Stage-B and Stage-A are evaluated once
    cache_lock = threading.Lock()
    prefix_cache: dict[tuple[int, ...], tuple[str, float, dict[str, float]]] = {
        tuple(p0_tok["prompt_ids"]): (gen0, lp0, top0)
    }

    def eval_prompt_worker(
        rec: dict[str, Any],
        tok_entry: dict[str, Any],
    ) -> tuple[dict[str, Any], list[tuple[float, float, int, float]]]:
        pid = rec["id"]
        domain = rec["domain"]
        prompt_ids = tok_entry["prompt_ids"]
        resp_ids = tok_entry["resp_ids"]
        steps = rec["steps"]
        n_eval = len(steps)
        assert len(prompt_ids) == int(rec["prompt_tokens"])
        assert len(resp_ids) == n_eval

        p_kl_cr = 0.0
        p_kl_rc = 0.0
        p_top1 = 0
        p_abs_dlp = 0.0
        rows_dom: list[tuple[float, float, int, float]] = []

        with httpx.Client(timeout=httpx.Timeout(300.0, connect=30.0)) as cli:
            for i in range(n_eval):
                pref = prompt_ids + resp_ids[:i]
                key = tuple(pref)
                with cache_lock:
                    cached = prefix_cache.get(key)
                if cached is None:
                    res = query_completion_logprobs(cli, base_url, model, pref, top_k=20)
                    with cache_lock:
                        prefix_cache[key] = res
                else:
                    res = cached
                gen_tok, gen_lp, top_cand = res
                st_ref = steps[i]
                top_ref = {str(t): float(lp) for t, lp in st_ref["top_logprobs"]}
                kl_cr, kl_rc, t1 = compute_kl_pair(top_ref, top_cand)

                ref_chosen_tok = st_ref["token"]
                lp_ref_chosen = float(st_ref["logprob"])
                if ref_chosen_tok in top_cand:
                    lp_cand_chosen = top_cand[ref_chosen_tok]
                else:
                    lp_cand_chosen = min(top_cand.values()) - 1.0 if top_cand else lp_ref_chosen
                abs_dlp = abs(lp_cand_chosen - lp_ref_chosen)

                p_kl_cr += kl_cr
                p_kl_rc += kl_rc
                p_top1 += int(t1)
                p_abs_dlp += abs_dlp
                rows_dom.append((kl_cr, kl_rc, int(t1), abs_dlp))

        p_summary = {
            "id": pid,
            "domain": domain,
            "positions_evaluated": n_eval,
            "mean_kl_tf_vs_ref": round(p_kl_cr / n_eval, 6),
            "mean_kl_ref_vs_tf": round(p_kl_rc / n_eval, 6),
            "top1_agreement_pct": round(100.0 * p_top1 / n_eval, 2),
            "mean_abs_delta_logprob": round(p_abs_dlp / n_eval, 6),
        }
        return p_summary, rows_dom

    def eval_against_reference(ref_label: str, ref_raw: dict[str, Any], tok_list: list[dict[str, Any]]) -> dict[str, Any]:
        records = ref_raw["records"]
        per_prompt: list[dict[str, Any]] = [None] * len(records)  # type: ignore[list-item]
        dom_buckets: dict[str, list[tuple[float, float, int, float]]] = defaultdict(list)

        # Evaluate up to 4 prompts concurrently across the 4 TensorFold lanes
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(eval_prompt_worker, rec, tok_e): idx
                for idx, (rec, tok_e) in enumerate(zip(records, tok_list))
            }
            for fut in concurrent.futures.as_completed(futs):
                idx = futs[fut]
                p_sum, rows_dom = fut.result()
                per_prompt[idx] = p_sum
                dom_buckets[p_sum["domain"]].extend(rows_dom)
                print(
                    f"[r1-kl:{ref_label}] {p_sum['id']:16s} ({p_sum['positions_evaluated']:3d} pos): "
                    f"KL(TF||Ref)={p_sum['mean_kl_tf_vs_ref']:.6f} KL(Ref||TF)={p_sum['mean_kl_ref_vs_tf']:.6f} "
                    f"Top1={p_sum['top1_agreement_pct']:.2f}%",
                    flush=True,
                )

        all_rows = [r for rows in dom_buckets.values() for r in rows]
        n_tot = len(all_rows)
        per_domain = {}
        for dom, rows in sorted(dom_buckets.items()):
            nd = len(rows)
            per_domain[dom] = {
                "positions": nd,
                "mean_kl_tf_vs_ref": round(sum(r[0] for r in rows) / nd, 6),
                "mean_kl_ref_vs_tf": round(sum(r[1] for r in rows) / nd, 6),
                "top1_agreement_pct": round(100.0 * sum(r[2] for r in rows) / nd, 2),
                "mean_abs_delta_logprob": round(sum(r[3] for r in rows) / nd, 6),
            }
        overall = {
            "positions": n_tot,
            "mean_kl_tf_vs_ref": round(sum(r[0] for r in all_rows) / n_tot, 6),
            "mean_kl_ref_vs_tf": round(sum(r[1] for r in all_rows) / n_tot, 6),
            "top1_agreement_pct": round(100.0 * sum(r[2] for r in all_rows) / n_tot, 2),
            "mean_abs_delta_logprob": round(sum(r[3] for r in all_rows) / n_tot, 6),
        }
        print(f"[r1-kl:{ref_label}] OVERALL ({n_tot} pos): {json.dumps(overall)}", flush=True)
        return {
            "reference_stage": ref_raw.get("stage", ref_label),
            "expected_positions": int(ref_raw["total_reference_positions"]),
            "overall": overall,
            "per_domain": per_domain,
            "per_prompt": per_prompt,
        }

    vs_stage_b = eval_against_reference("stage_b", ref_b_raw, tok_data["stage_b"])
    vs_stage_a = eval_against_reference("stage_a", ref_a_raw, tok_data["stage_a"])

    kl_b = vs_stage_b["overall"]["mean_kl_tf_vs_ref"]
    top1_b = vs_stage_b["overall"]["top1_agreement_pct"]
    kl_gate = kl_b <= 0.0055
    top1_gate = top1_b >= 98.5

    receipt = {
        "task": args.task_label,
        "timestamp_utc": utc_now(),
        "endpoint": f"{base_url}/v1",
        "model": model,
        "expert_topp": args.expert_topp_label,
        "unique_prefixes_queried": len(prefix_cache),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "primary_same_weights_vs_stage_b": vs_stage_b,
        "secondary_pre_waterfill_vs_stage_a": vs_stage_a,
        "surgical_v3_stage_b_vs_stage_a_reference": {
            "mean_kl_stage_b_vs_stage_a": 0.019409,
            "top1_agreement_pct": 97.45,
        },
        "exit_gates": {
            "kl_vs_stage_b_le_0_0055": kl_gate,
            "top1_vs_stage_b_ge_98_5": top1_gate,
            "all_passed": kl_gate and top1_gate,
        },
    }
    out_path = pathlib.Path(args.out_receipt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[r1-kl] Saved {out_path} ({out_path.stat().st_size} bytes)", flush=True)
    return receipt


# ---------------------------------------------------------------------------
# Subcommand 3: m6-battery (20-Task Hard Multi-Domain Intelligence & Wall-Clock)
# ---------------------------------------------------------------------------
def cmd_m6_battery(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url.rstrip("/")
    model = args.model
    tasks = build_20_tasks()

    mem_pre = {
        "asus": s2.probe_node_telemetry("asus"),
        "msi": s2.probe_node_telemetry("msi"),
    }

    with httpx.Client(timeout=httpx.Timeout(600.0, connect=30.0)) as client:
        m_before = s2.fetch_metrics(client, base_url)
        t_batt_0 = time.monotonic()

        task_results: list[dict[str, Any]] = []
        domain_pass: dict[str, list[int]] = {}
        think_tok_ests: list[int] = []
        thinking_comp_toks: list[int] = []

        for idx, task in enumerate(tasks):
            t0 = time.monotonic()
            payload: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": task["prompt"]}],
                "max_tokens": task["max_tokens"],
                "temperature": 0.0,
                "seed": 2026 + idx,
                "chat_template_kwargs": {"enable_thinking": bool(task["thinking"])},
            }
            if "tools" in task:
                payload["tools"] = task["tools"]
                payload["tool_choice"] = "auto"

            r = client.post(
                f"{base_url}/v1/chat/completions",
                json=payload,
                timeout=httpx.Timeout(600.0, connect=30.0),
            )
            r.raise_for_status()
            resp = r.json()
            elapsed_s = time.monotonic() - t0

            msg = resp["choices"][0]["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            usage = resp.get("usage") or {}
            comp_toks = int(usage.get("completion_tokens", 0))
            prompt_toks = int(usage.get("prompt_tokens", 0))

            if task["thinking"]:
                thinking_comp_toks.append(comp_toks)
                total_chars = max(1, len(reasoning) + len(content))
                est_think = int(round(comp_toks * (len(reasoning) / total_chars))) if reasoning else 0
                think_tok_ests.append(est_think)

            passed = False
            detail = ""
            if task["domain"] == "coding":
                code = extract_python_code(content)
                passed, detail = run_code_grader(code, task["test_harness"])
            elif "expected_int" in task:
                got_int = extract_final_int(content)
                passed = got_int == task["expected_int"]
                detail = f"got={got_int} exp={task['expected_int']}"
            elif "dsml_check" in task:
                passed, detail = grade_dsml_task(task["dsml_check"], msg)
            elif "expected_substrings" in task:
                passed = all(sub in content for sub in task["expected_substrings"])
                detail = f"matched={passed} preview={content[:80]!r}"

            dom = task["domain"]
            domain_pass.setdefault(dom, [0, 0])
            domain_pass[dom][1] += 1
            if passed:
                domain_pass[dom][0] += 1

            rec = {
                "id": task["id"],
                "domain": dom,
                "thinking": task["thinking"],
                "passed": passed,
                "detail": detail[:180],
                "elapsed_s": round(elapsed_s, 3),
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "reasoning_chars": len(reasoning),
                "content_chars": len(content),
                "est_think_tokens": think_tok_ests[-1] if task["thinking"] else 0,
            }
            task_results.append(rec)
            print(
                f"[m6:{args.label}] {idx+1:02d}/20 {task['id']:18s} pass={str(passed):5s} "
                f"t={elapsed_s:5.2f}s comp={comp_toks:4d} think_est={rec['est_think_tokens']:4d} ({detail[:60]})",
                flush=True,
            )

        battery_wall_s = time.monotonic() - t_batt_0
        m_after = s2.fetch_metrics(client, base_url)

    mem_post = {
        "asus": s2.probe_node_telemetry("asus"),
        "msi": s2.probe_node_telemetry("msi"),
    }
    tf_metrics = scrape_tf_metrics_summary(m_before, m_after)

    total_passed = sum(1 for x in task_results if x["passed"])
    dsml_passed = domain_pass.get("dsml_tools", [0, 0])[0]
    lc_passed = domain_pass.get("long_context", [0, 0])[0]
    asus_swap_delta = round(max(0.0, mem_post["asus"]["swap_used_mib"] - mem_pre["asus"]["swap_used_mib"]), 2)
    msi_swap_delta = round(max(0.0, mem_post["msi"]["swap_used_mib"] - mem_pre["msi"]["swap_used_mib"]), 2)

    gates = {
        "score_ge_16_of_20": total_passed >= 16,
        "dsml_4_of_4": dsml_passed == 4,
        "long_context_2_of_2": lc_passed == 2,
        "battery_wall_le_310s": battery_wall_s <= 310.0,
        "zero_swap_growth": asus_swap_delta == 0.0 and msi_swap_delta == 0.0,
        "all_passed": (
            total_passed >= 16
            and dsml_passed == 4
            and lc_passed == 2
            and battery_wall_s <= 310.0
            and asus_swap_delta == 0.0
            and msi_swap_delta == 0.0
        ),
    }

    receipt = {
        "task": args.task_label,
        "label": args.label,
        "timestamp_utc": utc_now(),
        "endpoint": f"{base_url}/v1",
        "model": model,
        "expert_topp": args.expert_topp_label,
        "total_passed": total_passed,
        "total_tasks": len(task_results),
        "pass_rate_pct": round(100.0 * total_passed / len(task_results), 2),
        "per_domain": {
            d: {"passed": v[0], "total": v[1], "pct": round(100.0 * v[0] / v[1], 1)}
            for d, v in domain_pass.items()
        },
        "battery_wall_s": round(battery_wall_s, 2),
        "v3_golden_reference": {
            "score": "18/20 (90.0%)",
            "battery_wall_s": 531.0,
            "wall_speedup_vs_v3_x": round(531.0 / battery_wall_s, 3) if battery_wall_s > 0 else 0.0,
        },
        "total_completion_tokens": sum(r["completion_tokens"] for r in task_results),
        "mean_think_tokens_on_reasoning_tasks": round(sum(think_tok_ests) / max(1, len(think_tok_ests)), 1),
        "mean_comp_tokens_on_reasoning_tasks": round(sum(thinking_comp_toks) / max(1, len(thinking_comp_toks)), 1),
        "tensorfold_metrics": tf_metrics,
        "mem_pre": mem_pre,
        "mem_post": mem_post,
        "asus_swap_growth_mib": asus_swap_delta,
        "msi_swap_growth_mib": msi_swap_delta,
        "exit_gates": gates,
        "tasks": task_results,
    }
    out_path = pathlib.Path(args.out_receipt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"[m6:{args.label}] SUMMARY: {total_passed}/20 ({receipt['pass_rate_pct']}%) | "
        f"wall={receipt['battery_wall_s']}s ({receipt['v3_golden_reference']['wall_speedup_vs_v3_x']}x vs V3 531s) | "
        f"alpha={tf_metrics['dspark_alpha']} | gates={gates['all_passed']}",
        flush=True,
    )
    return receipt


# ---------------------------------------------------------------------------
# Subcommand 4: long-ctx (64K -> 128K -> 256K Needle & Multi-Turn Prefix Reuse)
# ---------------------------------------------------------------------------
def build_unique_needle_haystack(
    rung_label: str,
    target_tokens: int,
    seed: int,
) -> tuple[str, dict[str, Any]]:
    """Build a unique uncached haystack of ~target_tokens with 3 needles at ~15%, ~52%, ~87% depth."""
    rng = random.Random(seed)
    # ~38.5 tokens per telemetry line -> target_tokens / 38.5 lines
    n_lines = max(500, int(target_tokens / 38.5))
    code_a = f"ORBIT-{rung_label}-{rng.randint(10000, 99999)}"
    val_a = rng.randint(1200, 4900)
    code_b = f"SOLAR-{rung_label}-{rng.randint(10000, 99999)}"
    val_b = rng.randint(1200, 4900)
    code_c = f"PULSAR-{rung_label}-{rng.randint(10000, 99999)}"
    val_c = rng.randint(1200, 4900)

    pos_a = int(n_lines * 0.15)
    pos_b = int(n_lines * 0.52)
    pos_c = int(n_lines * 0.87)

    salt = f"S3LC-{rung_label}-{rng.randint(100000, 999999)}"
    lines: list[str] = []
    for i in range(n_lines):
        if i == pos_a:
            lines.append(f"*** CRYPTO AUDIT PASSKEY A [{salt}]: {code_a} | VALUE_A={val_a} ***")
        elif i == pos_b:
            lines.append(f"*** CRYPTO AUDIT PASSKEY B [{salt}]: {code_b} | VALUE_B={val_b} ***")
        elif i == pos_c:
            lines.append(f"*** CRYPTO AUDIT PASSKEY C [{salt}]: {code_c} | VALUE_C={val_c} ***")
        else:
            v1 = rng.randint(100, 999)
            v2 = rng.randint(1000, 9999)
            lines.append(
                f"Frame {salt}-{i:06d}: rail_mv={v1} crc={v2:04x} link=roce_p{i%2} queue={i%64} state=NOMINAL."
            )
    text = "\n".join(lines)
    needles = {
        "code_a": code_a,
        "val_a": val_a,
        "code_b": code_b,
        "val_b": val_b,
        "code_c": code_c,
        "val_c": val_c,
        "sum_ac": val_a + val_c,
        "sum_abc": val_a + val_b + val_c,
        "depths_pct": [15, 52, 87],
    }
    return text, needles


def cmd_long_ctx(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url.rstrip("/")
    model = args.model
    mon = s2.DualNodeTelemetryMonitor(interval_s=2.0)
    mon.start()

    rungs_spec = [
        ("64K", 65536, 306401),
        ("128K", 131072, 312802),
        ("256K", 262144, 325603),
    ]
    rung_results: list[dict[str, Any]] = []

    try:
        with httpx.Client(timeout=httpx.Timeout(900.0, connect=30.0)) as client:
            for label, target_toks, seed in rungs_spec:
                haystack, nd = build_unique_needle_haystack(label, target_toks, seed)
                user_t1 = (
                    haystack
                    + "\n\nLocate CRYPTO AUDIT PASSKEY A (at ~15% depth) and CRYPTO AUDIT PASSKEY C (at ~87% depth). "
                    "Return the exact passkey strings for A and C, their integer values VALUE_A and VALUE_C, "
                    "and their exact integer sum (VALUE_A + VALUE_C). "
                    "Format the final line strictly as: `TURN1_RESULT: <code_a> | <code_c> | <sum_ac>`."
                )
                print(f"\n[long-ctx] Starting rung {label} Turn 1 (cold prefill ~{target_toks} tok)...", flush=True)
                r1 = s2.stream_chat(
                    client,
                    base_url,
                    {
                        "model": model,
                        "temperature": 0.0,
                        "max_tokens": 512,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "messages": [{"role": "user", "content": user_t1}],
                    },
                    timeout_s=900.0,
                )
                t1_txt = r1["content"]
                t1_ok = (
                    nd["code_a"] in t1_txt
                    and nd["code_c"] in t1_txt
                    and str(nd["sum_ac"]) in t1_txt
                )
                cold_ok = r1["cached_tokens"] == 0
                prefill_tok_s = round(r1["prompt_tokens"] / r1["ttft_s"], 2) if r1["ttft_s"] > 0 else 0.0
                print(
                    f"  [{label} T1] pt={r1['prompt_tokens']} cached={r1['cached_tokens']} "
                    f"cold_ttft={r1['ttft_s']:.3f}s ({prefill_tok_s:.1f} tok/s) recall_AC={t1_ok}",
                    flush=True,
                )

                # Turn 2: Multi-turn follow-up reusing exact Turn-1 conversation
                user_t2 = (
                    "Now locate CRYPTO AUDIT PASSKEY B (near ~52% depth) in the same log above. "
                    "Return the exact passkey string for B, its integer value VALUE_B, and the exact total sum "
                    "(VALUE_A + VALUE_B + VALUE_C). "
                    "Format the final line strictly as: `TURN2_RESULT: <code_b> | <sum_abc>`."
                )
                r2 = s2.stream_chat(
                    client,
                    base_url,
                    {
                        "model": model,
                        "temperature": 0.0,
                        "max_tokens": 512,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "messages": [
                            {"role": "user", "content": user_t1},
                            {"role": "assistant", "content": t1_txt},
                            {"role": "user", "content": user_t2},
                        ],
                    },
                    timeout_s=900.0,
                )
                t2_txt = r2["content"]
                t2_ok = (nd["code_b"] in t2_txt) and (str(nd["sum_abc"]) in t2_txt)
                cache_ratio = round(r2["cached_tokens"] / r2["prompt_tokens"], 5) if r2["prompt_tokens"] > 0 else 0.0
                prefix_ok = cache_ratio >= 0.99

                asus_now = s2.probe_node_telemetry("asus")
                msi_now = s2.probe_node_telemetry("msi")
                print(
                    f"  [{label} T2] pt={r2['prompt_tokens']} cached={r2['cached_tokens']} ({cache_ratio*100:.2f}%) "
                    f"warm_ttft={r2['ttft_s']:.3f}s recall_B={t2_ok} | "
                    f"MemAvail asus={asus_now['mem_avail_gib']}G msi={msi_now['mem_avail_gib']}G",
                    flush=True,
                )
                rung_results.append(
                    {
                        "label": label,
                        "target_tokens": target_toks,
                        "needles": nd,
                        "turn1_cold": {
                            "prompt_tokens": r1["prompt_tokens"],
                            "cached_tokens": r1["cached_tokens"],
                            "cold_verified": cold_ok,
                            "ttft_s": r1["ttft_s"],
                            "total_s": r1["total_s"],
                            "prefill_tok_s": prefill_tok_s,
                            "recall_a_c_sum_ok": t1_ok,
                            "reply_preview": t1_txt.strip()[:220],
                        },
                        "turn2_warm": {
                            "prompt_tokens": r2["prompt_tokens"],
                            "cached_tokens": r2["cached_tokens"],
                            "cache_ratio": cache_ratio,
                            "prefix_reuse_ge_99pct": prefix_ok,
                            "warm_ttft_s": r2["ttft_s"],
                            "total_s": r2["total_s"],
                            "recall_b_total_sum_ok": t2_ok,
                            "reply_preview": t2_txt.strip()[:220],
                        },
                        "all_3_needles_recalled": t1_ok and t2_ok,
                        "asus_mem_avail_gib_after": asus_now["mem_avail_gib"],
                        "msi_mem_avail_gib_after": msi_now["mem_avail_gib"],
                    }
                )
    finally:
        mon.stop()

    telem = mon.summary()
    all_needles = all(r["all_3_needles_recalled"] for r in rung_results)
    all_cold = all(r["turn1_cold"]["cold_verified"] for r in rung_results)
    all_prefix = all(r["turn2_warm"]["prefix_reuse_ge_99pct"] for r in rung_results)
    zero_swap = (
        telem["asus"]["swap_growth_max_mib"] == 0.0
        and telem["msi"]["swap_growth_max_mib"] == 0.0
    )
    mem_trough_ok = (
        telem["asus"]["mem_avail_gib_min"] >= 2.5
        and telem["msi"]["mem_avail_gib_min"] >= 2.5
    )

    gates = {
        "all_3_rungs_3of3_needles_recalled": all_needles,
        "all_turn1_cold_verified": all_cold,
        "all_turn2_prefix_reuse_ge_99pct": all_prefix,
        "zero_swap_growth_both_sparks": zero_swap,
        "mem_avail_trough_ge_2_5_gib_both": mem_trough_ok,
        "all_passed": all_needles and all_cold and all_prefix and zero_swap and mem_trough_ok,
    }

    receipt = {
        "task": "S3-3",
        "timestamp_utc": utc_now(),
        "endpoint": f"{base_url}/v1",
        "model": model,
        "expert_topp": "1.0 (unset / unpruned)",
        "rungs": rung_results,
        "dual_node_telemetry_2s": telem,
        "exit_gates": gates,
    }
    out_path = pathlib.Path(args.out_receipt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[long-ctx] Saved {out_path} | gates={gates}", flush=True)
    return receipt


# ---------------------------------------------------------------------------
# Subcommand 5: decode-4cell (Option C c=1 & c=4 decode comparison)
# ---------------------------------------------------------------------------
def cmd_decode_4cell(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url.rstrip("/")
    model = args.model
    prose_topics = [
        "hydrothermal vents along mid-ocean ridges and chemosynthetic ecosystems",
        "the engineering history of mechanical marine chronometers in the 18th century",
        "atmospheric gravity waves and clear-air turbulence over mountain ranges",
        "metallurgical grain boundary strengthening in nickel superalloys",
        "adaptive optics deformable mirrors in ground-based infrared telescopes",
        "glacial varve chronology and paleoclimate sediment reconstruction",
        "seismic shear-wave splitting in Earth's lower mantle",
        "acoustic impedance matching in ultrasonic medical transducers",
        "medieval Venetian glassmaking and cristallo silica purification",
        "pollinator coevolution with alpine cushion plants",
        "ionospheric scintillation effects on dual-frequency GNSS receivers",
        "phase-change thermal storage materials in concentrated solar receivers",
    ]
    code_topics = [
        "a lock-free ring buffer in C++20 with acquire/release atomics and full unit tests",
        "an incremental Merkle tree verifier in Rust with proof serialization",
        "a B+ tree index with node split/merge in Python without third-party packages",
        "a streaming LZ77 compressor and decompressor in Go with CRC32 framing",
        "a fixed-point Kalman filter for 3-axis IMU sensor fusion in C",
        "a cooperative coroutine scheduler with timer wheel in Rust",
        "an HTTP/2 HPACK static+dynamic header table decoder in Python",
        "a radix-16 LSD sort with SIMD-friendly histograms in C++20",
        "a write-ahead log (WAL) with checksummed segments and crash recovery in Go",
        "a red-black interval tree for memory range overlap queries in C++20",
        "a Pratt expression parser with AST evaluator and error spans in Python",
        "a persistent rope data structure with split/concat/index in Rust",
    ]

    cells: list[dict[str, Any]] = []
    cursor = 0
    with httpx.Client(timeout=httpx.Timeout(600.0, connect=30.0)) as client:
        for domain in ("prose", "code"):
            for temp in (0.0, 0.7):
                for conc in (1, 4):
                    m_before = s2.fetch_metrics(client, base_url)
                    payloads = []
                    for s_idx in range(conc):
                        topic = (prose_topics if domain == "prose" else code_topics)[(cursor + s_idx) % 12]
                        nonce = f"S3OPTC-{args.label}-{domain}-c{conc}-t{int(temp*10)}-s{s_idx}-{cursor}"
                        if domain == "prose":
                            prompt = (
                                f"[Ref {nonce}] Write a detailed, original technical essay of at least 700 words "
                                f"about {topic}. Use rich technical vocabulary and complete paragraphs."
                            )
                        else:
                            prompt = (
                                f"[Ref {nonce}] Write complete, idiomatic, well-commented source code implementing "
                                f"{topic}. Include data structures, core algorithms, and edge-case handling."
                            )
                        payloads.append(
                            {
                                "model": model,
                                "temperature": temp,
                                "max_tokens": 512,
                                "chat_template_kwargs": {"enable_thinking": False},
                                "messages": [{"role": "user", "content": prompt}],
                            }
                        )
                    cursor += conc

                    t_wall0 = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                        futs = [
                            pool.submit(
                                s2.stream_chat,
                                httpx.Client(timeout=httpx.Timeout(600.0, connect=30.0)),
                                base_url,
                                p,
                            )
                            for p in payloads
                        ]
                        res_list = [f.result() for f in futs]
                    wall_s = time.perf_counter() - t_wall0
                    m_after = s2.fetch_metrics(client, base_url)
                    draft_info = s2.diff_draft_metrics(m_before, m_after)

                    total_out = sum(r["completion_tokens"] for r in res_list)
                    mean_stream = round(sum(r["decode_tok_s"] for r in res_list) / len(res_list), 2)
                    max_dec_s = max(r["decode_s"] for r in res_list)
                    agg_dec = round(sum(max(1, r["completion_tokens"] - 1) for r in res_list) / max_dec_s, 2)
                    agg_e2e = round(total_out / wall_s, 2)

                    cell = {
                        "domain": domain,
                        "temperature": temp,
                        "concurrency": conc,
                        "wall_s": round(wall_s, 3),
                        "total_output_tokens": total_out,
                        "mean_stream_decode_tok_s": mean_stream,
                        "agg_decode_tok_s": agg_dec,
                        "agg_e2e_tok_s": agg_e2e,
                        "ttft_s": [r["ttft_s"] for r in res_list],
                        "draft_alpha": draft_info["alpha"],
                    }
                    cells.append(cell)
                    print(
                        f"[decode-4cell:{args.label}] {domain:5s} T={temp:.1f} c={conc}: "
                        f"stream={mean_stream:6.2f} agg_dec={agg_dec:6.2f} tok/s alpha={draft_info['alpha']}",
                        flush=True,
                    )

    c1_cells = [c for c in cells if c["concurrency"] == 1]
    c4_cells = [c for c in cells if c["concurrency"] == 4]
    c1_mean = round(sum(c["mean_stream_decode_tok_s"] for c in c1_cells) / len(c1_cells), 2)
    c1_code_t0 = next(c["mean_stream_decode_tok_s"] for c in c1_cells if c["domain"] == "code" and c["temperature"] == 0.0)
    c1_prose_t0 = next(c["mean_stream_decode_tok_s"] for c in c1_cells if c["domain"] == "prose" and c["temperature"] == 0.0)
    c4_code_t0 = next(c["agg_decode_tok_s"] for c in c4_cells if c["domain"] == "code" and c["temperature"] == 0.0)
    c4_mean_agg = round(sum(c["agg_decode_tok_s"] for c in c4_cells) / len(c4_cells), 2)

    out = {
        "timestamp_utc": utc_now(),
        "label": args.label,
        "expert_topp": args.expert_topp_label,
        "summary": {
            "c1_unweighted_4cell_mean_tok_s": c1_mean,
            "c1_code_t0_tok_s": c1_code_t0,
            "c1_prose_t0_tok_s": c1_prose_t0,
            "c4_code_t0_agg_decode_tok_s": c4_code_t0,
            "c4_unweighted_4cell_agg_decode_mean_tok_s": c4_mean_agg,
            "vs_v3_golden_c1_31_06_x": round(c1_mean / 31.06, 3),
            "vs_topp100_c1_45_64_x": round(c1_mean / 45.64, 3),
        },
        "cells": cells,
    }
    if args.out_json:
        p = pathlib.Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2) + "\n")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="TensorFold-Surgical S3 Shootout & Option-C Evaluator")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_san = sub.add_parser("sanity-logprobs")
    p_san.add_argument("--out-json", default="")

    p_kl = sub.add_parser("r1-kl")
    p_kl.add_argument("--task-label", default="S3-1")
    p_kl.add_argument("--expert-topp-label", default="1.0 (unset / unpruned)")
    p_kl.add_argument("--workers", type=int, default=4)
    p_kl.add_argument("--out-receipt", default=str(RECEIPT_DIR / "s3_1_r1_teacher_forced_kl_receipt.json"))

    p_m6 = sub.add_parser("m6-battery")
    p_m6.add_argument("--task-label", default="S3-2")
    p_m6.add_argument("--label", default="tf_topp100")
    p_m6.add_argument("--expert-topp-label", default="1.0 (unset / unpruned)")
    p_m6.add_argument("--out-receipt", default=str(RECEIPT_DIR / "s3_2_m6_4_battery_topp100_receipt.json"))

    p_lc = sub.add_parser("long-ctx")
    p_lc.add_argument("--out-receipt", default=str(RECEIPT_DIR / "s3_3_long_context_256k_receipt.json"))

    p_dec = sub.add_parser("decode-4cell")
    p_dec.add_argument("--label", default="tf_topp095")
    p_dec.add_argument("--expert-topp-label", default="0.95")
    p_dec.add_argument("--out-json", default="")

    args = ap.parse_args()
    if args.cmd == "sanity-logprobs":
        cmd_sanity_logprobs(args)
    elif args.cmd == "r1-kl":
        cmd_r1_kl(args)
    elif args.cmd == "m6-battery":
        cmd_m6_battery(args)
    elif args.cmd == "long-ctx":
        cmd_long_ctx(args)
    elif args.cmd == "decode-4cell":
        cmd_decode_4cell(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
