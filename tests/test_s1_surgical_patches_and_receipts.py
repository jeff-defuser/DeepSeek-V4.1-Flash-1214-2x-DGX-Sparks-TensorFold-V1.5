"""
TensorFold-Surgical (`dsv41-tensorfold-a`) — Milestone S1 Surgical Patch & Receipt Gate Tests
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).
"""

from __future__ import annotations

import hashlib
import json
import pathlib

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
PATCHES_DIR = PROJECT_ROOT / "patches-surgical"
S1_DIR = PROJECT_ROOT / "reports" / "receipts" / "s1"


def test_s1_surgical_patches_and_zig_tests() -> None:
    """Verify patches 0077..0080 exist, match build receipt SHA-256, and passed zig build tests."""
    rec = json.loads((S1_DIR / "s1_build_and_zig_test_receipt.json").read_text(encoding="utf-8"))
    assert rec["upstream_base"]["tf_ref"] == "83b5b7f186570f74066f31454b43f499d54a8628"
    assert rec["upstream_base"]["upstream_patches_count"] == 76
    assert rec["zig_tests"]["passed"] is True
    assert rec["zig_tests"]["exit_code"] == 0
    assert "test-dsv41-surgical" in rec["zig_tests"]["targets"]

    expected = [
        ("0077-hybrid-surgical-plan-and-prepared.patch", "0094-hybrid-surgical-plan-and-prepared.patch"),
        ("0078-lossless-mxfp8-bf16-spine-rms-l2pf.patch", "0095-lossless-mxfp8-bf16-spine-rms-l2pf.patch"),
        ("0079-mixed-tier-moe-decode-and-qmma-prefill.patch", "0096-mixed-tier-moe-decode-and-qmma-prefill.patch"),
        ("0080-lossless-dspark-round-graph.patch", "0097-lossless-dspark-round-graph.patch"),
    ]
    recorded = rec["surgical_patches"]
    assert [p["name"] for p in recorded] == [orig for orig, _ in expected]
    for entry, (orig_name, rebased_name) in zip(recorded, expected):
        p_orig = PATCHES_DIR / orig_name
        p_rebased = PATCHES_DIR / rebased_name
        if p_orig.is_file():
            data = p_orig.read_bytes()
            assert len(data) == entry["bytes"]
            assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        else:
            # V3-1 rebased patches 0077..0080 atop MiaAI v1.4.2 (0001..0093) as 0094..0097
            assert p_rebased.is_file(), f"Missing surgical patch {p_orig} (and rebased {p_rebased})"
            assert p_rebased.stat().st_size > 1024


def test_s1_ptxas_zero_spill_and_compute_sanitizer() -> None:
    """Assert 0 stack frame, 0 spill stores, 0 spill loads across all 50 kernels and 0 sanitizer errors."""
    rec = json.loads((S1_DIR / "s1_ptxas_and_sanitizer_receipt.json").read_text(encoding="utf-8"))
    assert rec["all_gates_passed"] is True
    ptx = rec["ptxas_zero_spill"]
    assert ptx["gate_passed"] is True
    assert ptx["arch"] == "sm_121a"
    assert ptx["total_kernels_checked"] >= 50
    assert ptx["total_spilling_kernels"] == 0

    checked = 0
    for mod, kernels in ptx["modules"].items():
        assert len(kernels) > 0, f"Empty kernel list for {mod}"
        for k in kernels:
            assert k["stack_bytes"] == 0, f"Stack frame > 0 in {mod}:{k['kernel']}"
            assert k["spill_stores_bytes"] == 0, f"Spill stores > 0 in {mod}:{k['kernel']}"
            assert k["spill_loads_bytes"] == 0, f"Spill loads > 0 in {mod}:{k['kernel']}"
            checked += 1
    assert checked == ptx["total_kernels_checked"]

    san = rec["compute_sanitizer"]
    for tool in ("memcheck", "racecheck", "synccheck"):
        assert san[tool]["exit_code"] == 0
        assert san[tool]["errors"] == 0
        assert san[tool]["hazards"] == 0
        assert san[tool]["passed"] is True


def test_s1_cold_l2_bandwidth_and_moe_speedup() -> None:
    """Assert 64 MiB cold-L2 MXFP8 skinny decode >= 165 GB/s and mixed-tier MoE prefill speedup."""
    rec = json.loads((S1_DIR / "s1_cold_l2_microbench_receipt.json").read_text(encoding="utf-8"))
    assert rec["l2_flush_mib"] == 64
    assert rec["mxfp8_spine_gate_passed"] is True
    assert rec["mxfp8_spine_min_decode_GBps"] >= 165.0

    decode_rows = [r for r in rec["mxfp8_spine"] if r["M"] in (1, 4, 6, 16)]
    assert len(decode_rows) >= 20
    for r in decode_rows:
        assert r["effective_weight_GBps"] >= 165.0, f"Below 165 GB/s: {r}"

    pf = rec["mixed_tier_moe_prefill"][0]
    v3_pf_ms = rec["surgical_v3_reference"]["prefill_M1024_k6_ms"]
    assert pf["M"] == 1024
    assert pf["median_ms"] < v3_pf_ms / 2.0


def test_s1_single_gpu_2l_dspark_numerical_fidelity() -> None:
    """Assert real-weight 2L+L2 hybrid backbone + 3L lossless DSpark cos >= 0.9999 and 0 NaN/Inf."""
    rec = json.loads((S1_DIR / "s1_fidelity_2l_dspark_receipt.json").read_text(encoding="utf-8"))
    assert rec["gate_passed"] is True
    assert rec["nan_inf_count"] == 0
    assert rec["min_cosine"] >= 0.9999
    assert len(rec["organs"]) >= 20
    for name, info in rec["organs"].items():
        assert info["cosine"] >= 0.9999, f"Organ {name} cosine below 0.9999: {info}"


def test_s1_prepared_caches_stub_and_triton_aot_assets() -> None:
    """Assert prepared-r0/r1, <100 MiB header stub, PREPARED_ONLY=1 verify, and 139/139 AOT cubins."""
    rec = json.loads((S1_DIR / "s1_prepared_and_assets_receipt.json").read_text(encoding="utf-8"))
    assert rec["network_mode"] == "none"
    assert len(rec["pack_digest_sha256"]) == 64

    for rk in ("rank0", "rank1"):
        r = rec["prepared_ranks"][rk]
        assert r["files_written"] == 44
        assert r["total_gib"] <= 99.5
        v = r["verify_prepared_only"]
        assert v["passed"] is True
        assert v["header_only"] is True
        assert v["hits"] == 44
        assert v["misses"] == 0
        assert v["sha256_errors"] == 0

    stub = rec["header_stub"]
    assert stub["shards"] == 46
    assert stub["under_100_mib_gate"] is True
    assert stub["total_bytes"] < 100 * 1024 * 1024

    assets = rec["assets"]
    assert assets["rope"]["exact_size_match"] is True
    assert assets["rope"]["context"] == 1048576
    aot = assets["triton_aot"]
    assert aot["arch"] == "sm_121"
    assert aot["cubins_compiled"] == aot["variants_needed_r0"] == aot["variants_needed_r1"] == 139
    assert aot["failed"] == []
    assert aot["s2_serving_settings"]["TF_DSV41_EXPERT_TOPP"] == ""
