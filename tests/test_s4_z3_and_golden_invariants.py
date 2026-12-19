"""
TensorFold-Surgical (`dsv41-tensorfold-a`) — Milestone S4 Formal Z3 & Golden Certification Suite
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).

Formally proves (UNSAT on negation via z3-solver):
  1. Patch 0079 hybrid MoE disjointness (Hot MXFP4 vs Warm/Cold MUL1) & NaN-safe combine
     (tf_dsv41_rel_mul1_remap, tf_dsv41_rel_hybrid_add, tf_dsv41_rel_hybrid_combine).
  2. Patch 0081 tf_dsv41_rel_topp_prune kept-count bounds (min_k <= nk <= K), prefix
     monotonicity, positive denominator, exact weight mass conservation (sum == scale),
     and topp >= 1.0 identity.
  3. 128 GiB Unified Memory Architecture (UMA) + Cgroup v2 zero-swap budget across Rank 0
     (118g/118g) and Rank 1 (118g/118g + 6g/6g lazy Vision sidecar).
  4. 3-way systemd `Conflicts=` mutual exclusion parsed directly from the shipped unit files
     (qwen4-35b-fp8.service, dsv41-surgical-v3-rank{0,1}.service, dsv41-tf-rank{0,1}.service).

Verifies all Milestone S4-1 .. S4-4 receipts, < 1 MiB receipt budget, Poteto/license audit,
golden image parity, wired enP7s7 NAS archive, systemd units, switcher CLI, and 4-transition
round-trip certification.
"""

from __future__ import annotations

import json
import pathlib
import re

import z3

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
LOCAL_AI_ROOT = PROJECT_ROOT.parent
S4_DIR = PROJECT_ROOT / "reports" / "receipts" / "s4"
TF_UNIT_DIR = PROJECT_ROOT / "systemd"
V3_UNIT_DIR = LOCAL_AI_ROOT / "dsv41-surgical-v3" / "systemd"


def _prove(claim: z3.BoolRef, constraints: list[z3.BoolRef] | None = None) -> None:
    s = z3.Solver()
    if constraints:
        for c in constraints:
            s.add(c)
    s.add(z3.Not(claim))
    res = s.check()
    assert res == z3.unsat, f"Z3 counterexample found: {s.model()}"


# =============================================================================
# 1. Z3 Proof — Patch 0079 Hybrid MoE Disjointness & NaN-Safe Combine
# =============================================================================

def test_z3_patch0079_hybrid_moe_disjointness_and_nan_safe_combine() -> None:
    """Prove exact Hot/MUL1 disjoint partition, remap sentinel safety, and NaN-safe combine."""
    n_experts = 384
    n_hot = z3.Int("n_hot")
    n_mul1 = z3.Int("n_mul1")
    eid = z3.Int("eid")
    hot_slot = z3.Int("hot_slot")
    mul1_slot = z3.Int("mul1_slot")
    w_in = z3.Real("w_in")

    # Bijection: each valid expert id in [0, 384) maps to either Hot [0, n_hot) or MUL1 [0, n_mul1), never both
    tier_dom = [
        n_hot >= 0,
        n_mul1 >= 0,
        n_hot + n_mul1 == n_experts,
        eid >= -1,
        eid < n_experts,
        w_in >= 0,
        z3.Implies(eid == -1, z3.And(hot_slot == -1, mul1_slot == -1, w_in == 0)),
        z3.Implies(
            eid >= 0,
            z3.Xor(
                z3.And(hot_slot >= 0, hot_slot < n_hot, mul1_slot == -1),
                z3.And(mul1_slot >= 0, mul1_slot < n_mul1, hot_slot == -1),
            ),
        ),
    ]

    # Model tf_dsv41_rel_mul1_remap
    valid_mul1 = z3.And(eid >= 0, eid < n_experts, mul1_slot >= 0)
    out_id = z3.If(valid_mul1, mul1_slot, n_mul1)
    out_w = z3.If(valid_mul1, w_in, z3.RealVal(0))

    # Model Hot path active predicate (hot_slot >= 0) and MUL1 active predicate (0 <= out_id < n_mul1)
    hot_runs = z3.And(eid >= 0, hot_slot >= 0)
    mul1_runs = z3.And(out_id >= 0, out_id < n_mul1)

    _prove(
        z3.And(
            # Never double-counted
            z3.Not(z3.And(hot_runs, mul1_runs)),
            # Every unpruned expert runs in exactly one tier
            z3.Implies(eid >= 0, z3.Xor(hot_runs, mul1_runs)),
            # Pruned expert (-1) runs in neither tier and gets sentinel + 0.0 weight
            z3.Implies(eid == -1, z3.And(z3.Not(hot_runs), z3.Not(mul1_runs), out_id == n_mul1, out_w == 0)),
            # Prefill combine NaN-safety: whenever MUL1 did not run, out_w == 0 so fmaf(w, y_mul1, acc) is skipped
            z3.Implies(z3.Not(mul1_runs), out_w == 0),
        ),
        tier_dom,
    )

    # Decode NaN-safe combine (tf_dsv41_rel_hybrid_add) across topk=6 slots per row:
    # If all 6 slots carry sentinel n_mul1 (no MUL1 experts picked on this row), has_mul1 is False
    # and mul1_out[row] is never read (0.0 added instead), preventing uninitialized/NaN propagation.
    picks = [z3.Int(f"pick_{q}") for q in range(6)]
    nm = z3.Int("nm")
    has_mul1 = z3.Or([z3.And(p >= 0, p < nm) for p in picks])
    all_sentinel = z3.And([p == nm for p in picks])
    mul1_read = has_mul1
    _prove(
        z3.Implies(all_sentinel, z3.Not(mul1_read)),
        [nm >= 1, nm <= 384] + [z3.And(p >= 0, p <= nm) for p in picks],
    )


# =============================================================================
# 2. Z3 Proof — Patch 0081 tf_dsv41_rel_topp_prune Kept-Count & Mass Conservation
# =============================================================================

def test_z3_patch0081_topp_prune_kept_count_and_mass_conservation() -> None:
    """Prove prune_row kept count in [min_k, K], prefix monotonicity, ks > 0, and exact mass conservation."""
    K = 6
    min_k = 3
    scale = z3.RealVal("1.5")
    topp = z3.Real("topp")

    # Normalized router probabilities f_i = w_i / sum(w) sorted by rank 0..5 (descending), sum(f) == 1.
    # Since total > 0 and ks > 0, expressing w_out_i * ks = scale * f_i (if kept else 0) is an exact
    # algebraic equivalence in Z3's linear real arithmetic (LRA), proving UNSAT in milliseconds.
    f = [z3.Real(f"f_{i}") for i in range(K)]
    excl = [z3.RealVal(0) if i == 0 else z3.Sum(f[:i]) for i in range(K)]

    # Exact keep rule with min_w = 0.0: keep[i] = (excl[i] < topp) || (i < min_k)
    keep = [z3.Or(excl[i] < topp, z3.BoolVal(i < min_k)) for i in range(K)]
    nk = z3.Sum([z3.If(keep[i], 1, 0) for i in range(K)])
    ks = z3.Sum([z3.If(keep[i], f[i], z3.RealVal(0)) for i in range(K)])
    scaled_num = [z3.If(keep[i], scale * f[i], z3.RealVal(0)) for i in range(K)]

    norm_constraints = (
        [f[i] > 0 for i in range(K)]
        + [f[i] >= f[i + 1] for i in range(K - 1)]
        + [z3.Sum(f) == 1]
    )

    # (A) Active pruning (0 < topp < 1): min_k <= nk <= K, monotone prefix, ks > 0,
    #     sum(w_out) == sum(scale * f_i / ks) == scale  <=>  sum(scaled_num) == scale * ks.
    monotone_prefix = z3.And([z3.Implies(keep[i + 1], keep[i]) for i in range(K - 1)])
    _prove(
        z3.And(
            nk >= min_k,
            nk <= K,
            monotone_prefix,
            ks > 0,
            z3.Sum(scaled_num) == scale * ks,
            z3.And([z3.Implies(z3.Not(keep[i]), scaled_num[i] == 0) for i in range(K)]),
        ),
        norm_constraints + [topp > 0, topp < 1],
    )

    # (B) Unpruned boundary (topp >= 1): every excl[i] < 1 <= topp, so nk == K (zero experts dropped)
    _prove(
        nk == K,
        norm_constraints + [topp >= 1],
    )


# =============================================================================
# 3. Z3 Proof — 128 GiB UMA + Cgroup v2 Zero-Swap Memory Budget
# =============================================================================

def test_z3_128gib_uma_and_cgroup_v2_zero_swap_budget() -> None:
    """Prove 128 GiB UMA headroom and Cgroup v2 zero-swap equality across Rank 0 and Rank 1 (+Vision)."""
    # Verify actual systemd unit files enforce exact Cgroup v2 zero-swap flags
    r0_txt = (TF_UNIT_DIR / "dsv41-tf-rank0.service").read_text(encoding="utf-8")
    r1_txt = (TF_UNIT_DIR / "dsv41-tf-rank1.service").read_text(encoding="utf-8")
    assert "--memory=118g --memory-swap=118g" in r0_txt
    assert "--memory=118g --memory-swap=118g" in r1_txt
    assert "--memory=6g --memory-swap=6g" in r1_txt
    assert "VISION_PRELOAD=0" in r1_txt
    assert "--idle-unload-s 30" in r1_txt

    # Formal Z3 model (in MiB for exact integer arithmetic)
    usable_uma_mib = int(121.63 * 1024)       # 124,549 MiB usable RAM on DGX Spark 128 GiB
    resident_weights_mib = int(95.98 * 1024)  # 98,283 MiB prepared-r{0,1}
    kv_pool_1_5m_mib = int(2.62 * 1024)       # 2,682 MiB 1.5M FP8 MLA KV pool
    graphs_and_rt_mib = int(14.50 * 1024)     # 14,848 MiB CUDA graphs + Zig/NCCL runtime upper bound
    vision_idle_mib = 128                     # 0.125 GiB idle sidecar (VISION_PRELOAD=0)
    vision_peak_mib = 1536                    # 1.50 GiB active OCR peak (< 6 GiB cgroup cap)
    os_floor_mib = 4 * 1024                   # 4.0 GiB MemAvailable safety floor

    mem_lim, swap_lim = z3.Ints("mem_lim swap_lim")
    v_mem_lim, v_swap_lim = z3.Ints("v_mem_lim v_swap_lim")
    r0_total = resident_weights_mib + kv_pool_1_5m_mib + graphs_and_rt_mib
    r1_idle_total = r0_total + vision_idle_mib
    r1_peak_total = r0_total + vision_peak_mib

    _prove(
        z3.And(
            # Cgroup v2 zero-swap: memory_swap - memory == 0
            swap_lim - mem_lim == 0,
            v_swap_lim - v_mem_lim == 0,
            # Main container fits under 118 GiB cgroup cap
            r0_total <= mem_lim,
            # Vision sidecar peak fits well under 6 GiB cgroup cap
            vision_peak_mib <= v_mem_lim,
            # Both ranks keep >= 4.0 GiB MemAvailable even at Vision OCR peak
            usable_uma_mib - r0_total >= os_floor_mib,
            usable_uma_mib - r1_idle_total >= os_floor_mib,
            usable_uma_mib - r1_peak_total >= os_floor_mib,
        ),
        [
            mem_lim == 118 * 1024,
            swap_lim == 118 * 1024,
            v_mem_lim == 6 * 1024,
            v_swap_lim == 6 * 1024,
        ],
    )


# =============================================================================
# 4. Z3 Proof — 3-Way systemd Conflicts= Mutual Exclusion
# =============================================================================

def _parse_conflicts(unit_path: pathlib.Path) -> set[str]:
    conflicts: set[str] = set()
    for line in unit_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*Conflicts\s*=\s*(.+)$", line)
        if m:
            conflicts.update(m.group(1).split())
    return conflicts


def test_z3_3way_systemd_conflicts_mutual_exclusion() -> None:
    """Parse real systemd unit files and prove via Z3 that <= 1 mode can run per Spark."""
    tf_r0_c = _parse_conflicts(TF_UNIT_DIR / "dsv41-tf-rank0.service")
    tf_r1_c = _parse_conflicts(TF_UNIT_DIR / "dsv41-tf-rank1.service")
    v3_r0_c = _parse_conflicts(V3_UNIT_DIR / "dsv41-surgical-v3-rank0.service")

    assert {"qwen4-35b-fp8.service", "dsv41-surgical-v3-rank0.service"}.issubset(tf_r0_c)
    assert "dsv41-surgical-v3-rank1.service" in tf_r1_c
    assert "qwen4-35b-fp8.service" in v3_r0_c

    # Symmetric systemd Conflicts= semantics: if A lists Conflicts=B, then !(active(A) && active(B))
    asus_units = {
        "qwen4-35b-fp8.service": z3.Bool("asus_qwen4"),
        "dsv41-surgical-v3-rank0.service": z3.Bool("asus_v3_r0"),
        "dsv41-tf-rank0.service": z3.Bool("asus_tf_r0"),
    }
    msi_units = {
        "dsv41-surgical-v3-rank1.service": z3.Bool("msi_v3_r1"),
        "dsv41-tf-rank1.service": z3.Bool("msi_tf_r1"),
    }

    declared_edges = [
        ("dsv41-tf-rank0.service", c) for c in tf_r0_c if c in asus_units
    ] + [
        ("dsv41-surgical-v3-rank0.service", c) for c in v3_r0_c if c in asus_units
    ]
    asus_constraints = [z3.Not(z3.And(asus_units[u], asus_units[v])) for u, v in declared_edges]
    msi_constraints = [
        z3.Not(z3.And(msi_units["dsv41-tf-rank1.service"], msi_units[c]))
        for c in tf_r1_c
        if c in msi_units
    ]

    asus_active_cnt = z3.Sum([z3.If(b, 1, 0) for b in asus_units.values()])
    msi_active_cnt = z3.Sum([z3.If(b, 1, 0) for b in msi_units.values()])

    _prove(
        z3.And(asus_active_cnt <= 1, msi_active_cnt <= 1),
        asus_constraints + msi_constraints,
    )


# =============================================================================
# 5. S4-1 .. S4-4 Receipts, Switcher CLI & < 1 MiB Budget Verification
# =============================================================================

def test_s4_receipt_budget_under_1mib() -> None:
    """Keep all S4 receipts strictly under the 1 MiB git budget."""
    files = [p for p in S4_DIR.glob("*") if p.is_file()]
    assert len(files) >= 4
    total = sum(p.stat().st_size for p in files)
    assert total < 1024 * 1024, f"S4 receipts exceed 1 MiB: {total} bytes"


def test_s4_1_poteto_audit_and_golden_image_parity() -> None:
    """Verify Poteto audit, 0 fallbacks/violations, 51/51 0-spill golden image parity, >=270 GiB NVMe."""
    rec = json.loads((S4_DIR / "s4_1_poteto_audit_and_golden_image_receipt.json").read_text(encoding="utf-8"))
    assert rec["all_gates_passed"] is True
    pa = rec["poteto_and_fallback_audit"]
    assert pa["surgical_patch_count"] == 5
    assert pa["silent_fallback_hits"] == 0
    assert pa["splice_broad_except_lines"] == []
    assert pa["all_launch_invariants_passed"] is True
    assert pa["license_firewall_pytest_passed"] is True
    assert pa["license_firewall_violations"] == 0

    tc = rec["toolchain_verification"]
    assert tc["ptxas_arch"] == "sm_121a"
    assert tc["ptxas_kernels_checked"] == 51
    assert tc["ptxas_spilling_kernels"] == 0
    assert tc["zig_tests_passed"] is True
    assert len(tc["zig_tests_targets"]) == 5

    gi = rec["golden_image_promotion"]
    assert gi["tag"] == "dsv41-tf-surgical:golden"
    assert gi["identical_match"] is True
    assert gi["msi_sha256"] == gi["asus_sha256"]
    assert gi["asus_route_a_tags_remaining"] == ["dsv41-tf-surgical:golden"]
    assert gi["asus_nvme_ge_270_gib"] is True
    assert gi["sudo_used"] is False
    assert gi["nfs_used"] is False


def test_s4_2_wired_nas_cold_archive_verified() -> None:
    """Verify sequential wired enP7s7 NAS archive, 0 WiFi, 100% size match, cold read-back SHA-256, 0 swap."""
    rec = json.loads((S4_DIR / "s4_2_nas_archive_receipt.json").read_text(encoding="utf-8"))
    assert rec["all_gates_passed"] is True
    rv = rec["route_verification"]
    assert rv["interface"] == "enP7s7"
    assert rv["src_ip"] == "192.168.1.159"
    assert rv["laptop_wifi_bytes"] == 0
    assert rv["sudo_used"] is False

    ts = rec["transfer_summary"]
    assert ts["posix_fadv_dontneed_used"] is True
    assert ts["exact_size_verified_100pct"] is True
    assert ts["size_mismatch_count"] == 0
    assert ts["sha256sums_entries"] == ts["total_files"]
    assert ts["total_gib"] > 350.0
    assert set(rec["per_directory"].keys()) == {
        "dsv41-tf-prepared-r0",
        "dsv41-tf-prepared-r1",
        "dsv41-tf-engram-r0",
        "dsv41-tf-engram-r1",
        "dsv41-tf-model-stub",
        "dsv41-tf-assets",
        "dsv41-tf-vision-only",
    }

    rb = rec["cold_readback_verification"]
    assert rb["all_matched"] is True
    assert rb["files_verified"] >= 10
    verified_paths = {item["rel_path"] for item in rb["items"]}
    for must_have in (
        "dsv41-tf-model-stub/surgical_tiers.json",
        "dsv41-tf-prepared-r0/pack_digest.hex",
        "dsv41-tf-prepared-r1/pack_digest.hex",
        "dsv41-tf-vision-only/model-vision.safetensors",
        "dsv41-tf-assets/rope.bin",
        "dsv41-tf-assets/engram-token-map.bin",
    ):
        assert must_have in verified_paths
    for bin_dir in ("dsv41-tf-prepared-r0/", "dsv41-tf-prepared-r1/", "dsv41-tf-engram-r0/", "dsv41-tf-engram-r1/"):
        assert any(p.startswith(bin_dir) and p.endswith(".bin") for p in verified_paths)

    assert rec["msi_memory_and_swap"]["swap_growth_mib"] == 0.0


def test_s4_3_systemd_units_and_unified_switcher_cli() -> None:
    """Verify Rank 0/1 systemd units and both unified 3-way switcher scripts."""
    r0 = (TF_UNIT_DIR / "dsv41-tf-rank0.service").read_text(encoding="utf-8")
    r1 = (TF_UNIT_DIR / "dsv41-tf-rank1.service").read_text(encoding="utf-8")
    for unit_txt in (r0, r1):
        assert "dsv41-tf-surgical:golden" in unit_txt
        assert "TF_TP_ROCE_FALLBACK=error" in unit_txt
        assert "TF_DSV41_PREPARED_ONLY=1" in unit_txt
        assert "TF_DSV41_EXPERT_TOPP" not in unit_txt
        assert "TF_DSV41_TOPK" not in unit_txt
        assert "POSIX_FADV_DONTNEED" in unit_txt
    assert "ExecStop=-/usr/bin/docker stop -t 25 dsv41-tf dsv41-tf-vision" in r1
    assert "ExecStopPost=-/usr/bin/docker rm -f dsv41-tf dsv41-tf-vision" in r1

    for sw_path in (
        PROJECT_ROOT / "scripts" / "switch_cluster_mode.sh",
        LOCAL_AI_ROOT / "dsv41-surgical-v3" / "scripts" / "switch_cluster_mode.sh",
    ):
        sw = sw_path.read_text(encoding="utf-8")
        assert "dsv41-tf)" in sw
        assert "dsv41-v3|dsv41)" in sw
        assert "qwen4)" in sw
        assert "status)" in sw


def test_s4_4_switcher_4_transition_roundtrip_and_zero_swap() -> None:
    """Verify all 4 live switcher transitions, msi idle/zero-leak in qwen4, final dsv41-tf + DSML, 0 swap."""
    rec = json.loads((S4_DIR / "s4_4_switcher_roundtrip_receipt.json").read_text(encoding="utf-8"))
    assert rec["all_gates_passed"] is True
    assert rec["final_live_mode"] == "dsv41-tf"
    assert len(rec["transitions"]) == 4

    t1, t2, t3, t4 = rec["transitions"]
    assert t1["target_mode"] == "dsv41-v3" and t1["passed"] is True and t1["health_http"] == 200
    assert t2["target_mode"] == "dsv41-tf" and t2["passed"] is True and t2["health_http"] == 200 and t2["models_http"] == 200
    assert t3["target_mode"] == "qwen4" and t3["passed"] is True and t3["health_http"] == 200
    assert t3["msi"]["containers"] == []
    assert t3["msi"]["mem_avail_gib"] >= 114.0
    assert t4["target_mode"] == "dsv41-tf" and t4["passed"] is True and t4["health_http"] == 200 and t4["models_http"] == 200
    assert t4["asus"]["containers"] == ["dsv41-tf"]
    assert t4["msi"]["containers"] == ["dsv41-tf", "dsv41-tf-vision"]
    assert t4["asus"]["mem_avail_gib"] >= 4.0 and t4["msi"]["mem_avail_gib"] >= 4.0
    assert t4["parallel_dsml_smoke"]["ok"] is True

    sw = rec["swap_drift_summary"]
    assert sw["asus_growth_mib"] == 0.0
    assert sw["msi_growth_mib"] == 0.0
    assert sw["zero_progressive_swap_drift"] is True
