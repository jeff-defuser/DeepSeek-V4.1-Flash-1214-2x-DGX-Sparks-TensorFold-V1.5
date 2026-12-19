"""
TensorFold-Surgical (`dsv41-tensorfold-a`) — Milestone S2 TP=2 Bring-Up & Throughput Gate Tests
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).
"""

from __future__ import annotations

import json
import pathlib

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
S2_DIR = PROJECT_ROOT / "reports" / "receipts" / "s2"


def test_s2_receipt_budget_under_1mib() -> None:
    """Keep all S2 receipts strictly under the 1 MiB git budget."""
    files = list(S2_DIR.glob("*"))
    assert len(files) >= 5
    total = sum(p.stat().st_size for p in files if p.is_file())
    assert total < 1024 * 1024, f"S2 receipts exceed 1 MiB: {total} bytes"


def test_s2_1_asus_reclamation_and_hardlinks() -> None:
    """Verify stage-a-rank0 & :m5/:m6 reclamation kept stage-b-rank0 and golden images 100% intact."""
    rec = json.loads((S2_DIR / "s2_1_asus_reclamation_receipt.json").read_text(encoding="utf-8"))
    assert rec["nas_backup_verified_on_msi"]["bytes"] > 100 * 1024**3
    assert rec["reclaimed_gib"] >= 90.0
    assert rec["post_df_avail_gib"] >= 480.0
    assert rec["golden_images_verified"]["dsv41-surgical-v3:golden"].startswith("sha256:145bf6f5bcb4")
    assert rec["golden_images_verified"]["qwen4-surgical-v2.31:golden"].startswith("sha256:6bb96cfe6be0")
    sb = rec["stage_b_integrity"]
    assert sb["exact_path_size_inode_match"] is True
    assert sb["file_count"] == len(rec["pre_stage_b_manifest"]) == len(rec["post_stage_b_manifest"])


def test_s2_2_cx7_staging_and_disk_headroom() -> None:
    """Verify zero-sudo, zero-NFS CX7 staging, identical image SHA-256, and >=270 GiB free NVMe on asus."""
    rec = json.loads((S2_DIR / "s2_2_cx7_staging_receipt.json").read_text(encoding="utf-8"))
    assert rec["sudo_used"] is False
    assert rec["nfs_used"] is False
    assert rec["image"]["identical_match"] is True
    assert rec["image"]["asus_sha256"] == rec["image"]["msi_sha256"]
    assert rec["image"]["asus_sha256"] == "sha256:9391d1b0e5290b7b438c185dfedd3cb15935f9235b74b4b28a55d32adf240bf6"
    for d in ("dsv41-tf-model-stub", "dsv41-tf-assets", "dsv41-tf-engram-r0", "dsv41-tf-prepared-r0"):
        assert rec["staged_directories"][d]["exact_match_with_msi"] is True
    health = rec["post_staging_health"]
    assert health["asus_df_avail_gib"] >= 270.0
    assert health["asus_mem_avail_gib"] > 110.0
    assert health["msi_mem_avail_gib"] > 110.0


def test_s2_3_tp2_boot_and_roce_integrity() -> None:
    """Verify 44/44 prepared hits, 0 AOT misses, 0 silent fallbacks, dual-HCA RoCE fast-path, and >=4 GiB MemAvailable."""
    rec = json.loads((S2_DIR / "s2_3_tp2_boot_receipt.json").read_text(encoding="utf-8"))
    assert rec["all_boot_gates_passed"] is True
    assert rec["models_api_200_ok"] is True
    assert rec["context_length"] == 1048576
    assert rec["capabilities"]["vision"] is True
    assert rec["capabilities"]["prediction"] is True
    assert rec["capabilities"]["prompt_cache"] is True
    for rk in ("rank0_asus", "rank1_msi"):
        r = rec[rk]
        assert r["prepared_hits"] == 44
        assert r["prepared_built"] == 0
        assert r["triton_aot_misses"] == 0
        assert r["silent_fallbacks"] == 0
        assert r["roce_fast_active"] is True
        assert len(r["roce_hcas"]) == 2
        assert r["mem_avail_gib"] >= 4.0


def test_s2_4_six_point_smoke_gate() -> None:
    """Assert 6/6 functional & fidelity smoke checks PASS with 0.0 MiB swap growth on both Sparks."""
    rec = json.loads((S2_DIR / "s2_4_smoke_gate_receipt.json").read_text(encoding="utf-8"))
    assert rec["all_passed"] is True
    assert rec["passed_count"] == 6
    c = rec["checks"]
    assert c["smoke_1_think_and_0073_grounding"]["passed"] is True
    assert c["smoke_1_think_and_0073_grounding"]["masking_token_delta"] > 0
    assert c["smoke_2_parallel_dsml_and_non_misfire"]["passed"] is True
    assert c["smoke_3_greedy_determinism"]["passed"] is True
    assert c["smoke_3_greedy_determinism"]["unique_hashes"] == 1
    assert c["smoke_4_40k_prefix_cache_reuse"]["passed"] is True
    assert c["smoke_4_40k_prefix_cache_reuse"]["turn2_cache_ratio"] >= 0.99
    assert c["smoke_4_40k_prefix_cache_reuse"]["turn2_warm_ttft_s"] < 1.0
    assert c["smoke_5_vision_ocr_and_mem_recovery"]["passed"] is True
    assert c["smoke_5_vision_ocr_and_mem_recovery"]["exact_ocr_match"] is True
    assert c["smoke_5_vision_ocr_and_mem_recovery"]["idle_unloaded_logged"] is True
    assert c["smoke_6_zero_swap_and_mem_headroom"]["passed"] is True
    assert c["smoke_6_zero_swap_and_mem_headroom"]["asus_swap_growth_mib"] == 0.0
    assert c["smoke_6_zero_swap_and_mem_headroom"]["msi_swap_growth_mib"] == 0.0


def test_s2_5_prefill_2x_zero_swap_and_code_decode() -> None:
    """Verify >=2.0x 32K cold prefill speedup, 0.0 MiB progressive swap growth, and >=1.7x code c=1 decode."""
    rec = json.loads((S2_DIR / "s2_5_throughput_matrix_receipt.json").read_text(encoding="utf-8"))
    gates = rec["exit_gates"]
    assert gates["all_cold_prefills_verified"] is True
    assert gates["prefill_32k_gate_ge_2_0x_passed"] is True
    assert gates["prefill_32k_speedup_x"] >= 2.0
    assert gates["zero_swap_growth_both_passed"] is True
    assert rec["dual_node_telemetry_2s"]["asus"]["swap_growth_max_mib"] == 0.0
    assert rec["dual_node_telemetry_2s"]["msi"]["swap_growth_max_mib"] == 0.0
    assert rec["dual_node_telemetry_2s"]["asus"]["mem_avail_gib_min"] >= 4.0
    assert rec["dual_node_telemetry_2s"]["msi"]["mem_avail_gib_min"] >= 4.0
    assert gates["measured_c1_code_t0_tok_s"] / gates["v3_golden_c1_decode_tok_s"] >= 1.7


def test_s2_5_c1_decode_roofline_and_option_c_handoff() -> None:
    """Record exact S2 decode roofline under EXPERT_TOPP=1.0 and User Option C handoff to S3 + EXPERT_TOPP=0.95 A/B."""
    rec = json.loads((S2_DIR / "s2_5_throughput_matrix_receipt.json").read_text(encoding="utf-8"))
    gates = rec["exit_gates"]
    assert gates["measured_c1_code_t0_tok_s"] >= 52.80, (
        f"Expected code T=0.0 c=1 >= 52.80 tok/s (1.70x V3 Golden), got {gates['measured_c1_code_t0_tok_s']}"
    )
    assert gates["measured_c1_decode_mean_tok_s"] >= 45.0, (
        f"Expected unweighted 4-cell c=1 decode mean >= 45.0 tok/s (1.469x GB10 DRAM roofline under EXPERT_TOPP=1.0, "
        f"approved under User Option C for S3 + EXPERT_TOPP=0.95 A/B), got {gates['measured_c1_decode_mean_tok_s']}"
    )
    assert gates["prefill_32k_speedup_x"] >= 2.0, (
        f"Expected 32K prefill speedup >= 2.0x, got {gates['prefill_32k_speedup_x']}"
    )
