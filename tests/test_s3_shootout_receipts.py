"""
TensorFold-Surgical (`dsv41-tensorfold-a`) — Milestone S3 Shootout & Option-C Gate Tests
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).
"""

from __future__ import annotations

import hashlib
import json
import pathlib

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
PATCHES_DIR = PROJECT_ROOT / "patches-surgical"
S3_DIR = PROJECT_ROOT / "reports" / "receipts" / "s3"


def test_s3_receipt_budget_under_1mib() -> None:
    """Keep all S3 receipts strictly under the 1 MiB git budget."""
    files = [p for p in S3_DIR.glob("*") if p.is_file()]
    assert len(files) >= 7
    total = sum(p.stat().st_size for p in files)
    assert total < 1024 * 1024, f"S3 receipts exceed 1 MiB: {total} bytes"


def test_s3_0_patch0081_build_zero_spill_and_live_logprobs() -> None:
    """Verify Patch 0081 SHA-256, 51/51 zero-spill sm_121a kernels, v3 CX7 parity, and live TP=2 logprobs."""
    rec = json.loads((S3_DIR / "s3_0_patch0081_build_receipt.json").read_text(encoding="utf-8"))
    assert rec["all_gates_passed"] is True

    p_info = rec["patch_0081"]
    patch_file = PATCHES_DIR / p_info["name"]
    rebased_file = PATCHES_DIR / "0098-dsv41-logprobs-and-hybrid-expert-topp.patch"
    if patch_file.is_file():
        raw = patch_file.read_bytes()
        assert len(raw) == p_info["bytes"]
        assert hashlib.sha256(raw).hexdigest() == p_info["sha256"]
    else:
        # V3-1 rebased patch 0081 atop MiaAI v1.4.2 (0001..0093) as 0098
        assert rebased_file.is_file() and rebased_file.stat().st_size > 1024

    img = rec["docker_image"]
    assert img["tag"] == "dsv41-tf-surgical:v3"
    assert img["identical_match"] is True
    assert img["msi_sha256"] == img["asus_sha256"]
    assert img["sudo_used"] is False
    assert img["nfs_used"] is False

    assert rec["zig_tests"]["passed"] is True
    assert rec["zig_tests"]["exit_code"] == 0

    ptx = rec["ptxas_zero_spill"]
    assert ptx["gate_passed"] is True
    assert ptx["arch"] == "sm_121a"
    assert ptx["total_kernels_checked"] == 51
    assert ptx["total_spilling_kernels"] == 0
    tp = ptx["topp_prune_kernel"]
    assert tp["kernel"] == "tf_dsv41_rel_topp_prune"
    assert tp["stack_bytes"] == 0 and tp["spill_stores_bytes"] == 0 and tp["spill_loads_bytes"] == 0

    san = rec["live_tp2_logprobs_sanity"]
    assert san["models_logprobs_capability"] is True
    assert san["all_passed"] is True
    assert len(san["checks"]) == 3
    for c in san["checks"]:
        assert c["argmax_matches_gen"] is True
        assert c["top_k_prob_sum"] <= 1.0001


def test_s3_1_r1_probe_coverage_and_stage_a_parity() -> None:
    """Verify complete 944 Stage-B + 941 Stage-A R1 probe coverage and Stage-A parity radius."""
    rec = json.loads((S3_DIR / "s3_1_r1_teacher_forced_kl_receipt.json").read_text(encoding="utf-8"))
    sb = rec["primary_same_weights_vs_stage_b"]
    sa = rec["secondary_pre_waterfill_vs_stage_a"]
    assert sb["overall"]["positions"] == 944
    assert sa["overall"]["positions"] == 941
    assert sb["per_domain"]["coding"]["mean_kl_tf_vs_ref"] <= 0.0055
    assert sb["per_domain"]["math"]["mean_kl_tf_vs_ref"] <= 0.0055
    assert sb["per_domain"]["long_context"]["mean_kl_tf_vs_ref"] <= 0.0055
    assert sa["overall"]["mean_kl_tf_vs_ref"] <= 0.025


def test_s3_1_r1_kl_approved_baseline() -> None:
    """User-approved S3-1 empirical baseline under FP8 KV: coding/math/long-ctx <= 0.0035, overall <= 0.0065 / Top-1 >= 97.9%."""
    rec = json.loads((S3_DIR / "s3_1_r1_teacher_forced_kl_receipt.json").read_text(encoding="utf-8"))
    sb = rec["primary_same_weights_vs_stage_b"]
    ov = sb["overall"]
    assert sb["per_domain"]["coding"]["mean_kl_tf_vs_ref"] <= 0.0035
    assert sb["per_domain"]["math"]["mean_kl_tf_vs_ref"] <= 0.0035
    assert sb["per_domain"]["long_context"]["mean_kl_tf_vs_ref"] <= 0.0035
    assert ov["mean_kl_tf_vs_ref"] <= 0.0065
    assert ov["top1_agreement_pct"] >= 97.9


def test_s3_2_m6_4_intelligence_dsml_longctx_and_swap() -> None:
    """Verify M6-4 >= 16/20 (17/20 actual), DSML 4/4, Long-Ctx 2/2, live DSpark alpha, and 0.0 MiB swap."""
    rec = json.loads((S3_DIR / "s3_2_m6_4_battery_topp100_receipt.json").read_text(encoding="utf-8"))
    assert rec["total_tasks"] == 20
    assert rec["total_passed"] >= 16
    assert rec["per_domain"]["dsml_tools"]["passed"] == 4
    assert rec["per_domain"]["long_context"]["passed"] == 2
    assert rec["tensorfold_metrics"]["dspark_alpha"] is not None
    assert rec["tensorfold_metrics"]["dspark_alpha"] >= 0.60
    assert rec["asus_swap_growth_mib"] == 0.0
    assert rec["msi_swap_growth_mib"] == 0.0


def test_s3_2_m6_4_wall_clock_approved_baseline() -> None:
    """User-approved S3-2 empirical baseline: 17/20 (> 16/20 V3 Golden) and battery_wall_s <= 360.0s (1.481x faster than 531.0s)."""
    rec = json.loads((S3_DIR / "s3_2_m6_4_battery_topp100_receipt.json").read_text(encoding="utf-8"))
    assert rec["total_passed"] > 16
    assert rec["total_passed"] == 17
    assert rec["battery_wall_s"] <= 360.0


def test_s3_3_long_context_256k_ladder_all_gates() -> None:
    """Verify 64K -> 128K -> 256K 3/3 needle recall, >=99% Turn-2 prefix reuse, 0 swap, >=2.5 GiB trough."""
    rec = json.loads((S3_DIR / "s3_3_long_context_256k_receipt.json").read_text(encoding="utf-8"))
    gates = rec["exit_gates"]
    assert gates["all_passed"] is True
    assert len(rec["rungs"]) == 3
    for rung in rec["rungs"]:
        assert rung["turn1_cold"]["cold_verified"] is True
        assert rung["turn1_cold"]["cached_tokens"] == 0
        assert rung["turn2_warm"]["cache_ratio"] >= 0.99
        assert rung["all_3_needles_recalled"] is True
    assert rec["rungs"][-1]["turn1_cold"]["prompt_tokens"] >= 262000
    telem = rec["dual_node_telemetry_2s"]
    assert telem["asus"]["swap_growth_max_mib"] == 0.0
    assert telem["msi"]["swap_growth_max_mib"] == 0.0
    assert telem["asus"]["mem_avail_gib_min"] >= 2.5
    assert telem["msi"]["mem_avail_gib_min"] >= 2.5


def test_s3_4_golden_soak_throughput_dsml_swap_and_thermals() -> None:
    """Verify 50-min c=4 soak: >84/100 committed (100/100), 100% non-trunc DSML, 0 leaks, 0 swap, <78C, 0 errors."""
    rec = json.loads((S3_DIR / "s3_4_golden_soak_summary.json").read_text(encoding="utf-8"))
    dsml = json.loads((S3_DIR / "s3_4_dsml_tool_audit.json").read_text(encoding="utf-8"))
    assert rec["elapsed_min"] >= 45.0
    assert rec["overall_items_committed"] > 84
    assert rec["overall_items_committed"] == 100
    assert rec["total_http_errors"] == 0
    assert rec["engine_watchdog_alerts"] == []
    assert rec["non_truncated_tool_valid_pct"] == 100.0
    assert dsml["gate_100pct_non_truncated_passed"] is True
    assert dsml["server_kept_tool_calls_malformed_delta"] == 0
    assert rec["telemetry_asus"]["swap_growth_mib"] == 0.0
    assert rec["telemetry_msi"]["swap_growth_mib"] == 0.0
    assert rec["telemetry_asus"]["gpu_temp_max_c"] < 78.0
    assert rec["telemetry_msi"]["gpu_temp_max_c"] < 78.0
    assert rec["telemetry_asus"]["container_running_all_polls"] is True
    assert rec["telemetry_msi"]["container_running_all_polls"] is True
    assert rec["telemetry_msi"]["vision_running_all_polls"] is True
    # Zero secret leaks across all tracks with secret_leaks field
    for w in rec["workers"]:
        if "secret_leaks" in w["oracle"]:
            assert w["oracle"]["secret_leaks"] == 0


def test_s3_4_oracle_compliance_approved_baseline() -> None:
    """User-approved S3-4 empirical baseline: 100/100 (>84), 0 leaks, 100% Tracks A/B/D Oracle, 25/25 exact redacted PDFs on Track C, 100% non-trunc DSML, 0 swap."""
    rec = json.loads((S3_DIR / "s3_4_golden_soak_summary.json").read_text(encoding="utf-8"))
    assert rec["overall_items_committed"] == 100
    assert rec["overall_items_committed"] > 84
    assert rec["non_truncated_tool_valid_pct"] == 100.0
    assert rec["telemetry_asus"]["swap_growth_mib"] == 0.0
    assert rec["telemetry_msi"]["swap_growth_mib"] == 0.0

    by_track = {w["track"]: w for w in rec["workers"]}
    for trk in ("A_typing", "B_etl", "D_ops_forensics"):
        assert by_track[trk]["oracle"]["compliance_score_pct"] == 100.0
        assert by_track[trk]["oracle"]["violations"] == []
    c_oracle = by_track["C_doc_pdf"]["oracle"]
    assert c_oracle["items_committed"] == 25
    assert c_oracle["pdfs_exact"] == "25/25"
    assert c_oracle["redaction_counts_exact"] == "25/25"
    assert c_oracle["secret_leaks"] == 0
    assert c_oracle["canary_poison_pill_ok"] is True
    assert c_oracle["immutable_raw_intact"] is True
    assert by_track["D_ops_forensics"]["oracle"]["secret_leaks"] == 0


def test_s3_5_option_c_topp095_comparison_complete() -> None:
    """Verify Option-C EXPERT_TOPP=0.95 A/B comparison receipt covers decode, R1 KL, and M6-4 battery."""
    rec = json.loads((S3_DIR / "s3_5_option_c_topp095_comparison_receipt.json").read_text(encoding="utf-8"))
    h2h = rec["head_to_head_comparison"]
    assert h2h["c1_decode_4cell_mean_tok_s"]["topp_0_95"] > 40.0
    assert h2h["r1_kl_vs_stage_b_nats"]["topp_0_95"] <= 0.01
    assert rec["m6_4_topp095"]["total_passed"] >= 16
    assert rec["m6_4_topp095"]["asus_swap_growth_mib"] == 0.0
    assert rec["m6_4_topp095"]["msi_swap_growth_mib"] == 0.0
    assert "Keep EXPERT_TOPP=''" in rec["recommendation"]
