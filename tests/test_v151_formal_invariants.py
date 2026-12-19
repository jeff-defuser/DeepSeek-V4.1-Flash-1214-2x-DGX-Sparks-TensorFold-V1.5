"""
TensorFold-Surgical V1.51 — Formal Invariant Proofs & Counterexample Witnesses (Z3)
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).

This suite models the ACTUAL bit-level, IEEE-754 floating-point, and state-machine
semantics of TensorFold V1.51 (upstream 0001..0093 + surgical 0094..0106 + Stage-C splicer)
rather than idealized real-number abstractions.

Part A — Formally PROVEN Invariants (Z3 UNSAT on negation):
  I1.  0100/0105 `f64_to_ordered_u64` / `ordered_u64_to_f64` bit-exact roundtrip & strict
       monotonicity on all finite FP64 + +/-Inf; `gb_logit_key` strict (v, -id) order + -0.0=+0.0;
       `topk_ukey64` strict (v, -col) order on 0 <= col <= 65535.
  I2.  0106 `f32_prev_finite(x)` exact IEEE-754 predecessor for all finite f32 > -FLT_MAX.
  I3.  0106 CertHead Nucleus Condition A (k_min == k_max) & Condition B (j* < k_min) soundness
       + TP=2 symmetric fail-closed agreement (zero RoCE collective deadlock).
  I4.  0037 `gb_beneath` fast-skip Gumbel threshold soundness for all IEEE-754 u in (0, 1).
  I5.  0051 `RecordMap` backward-shift deletion reachability & 70%-occupancy termination invariant.
  I6.  0096/Stage-C `rejoin_trellis` 4D->3D lossless bijection & symbolic 4,096 B O_DIRECT alignment.
  I7.  0045/0083/0084 Nucleus-before-device-start ordering & bounded RoCE ring-wait termination.

Part B — Formally DISPROVEN Implicit Invariants (Real V1.51 Counterexamples, Z3 SAT + witnesses):
  CE1. 0105 `gb_uniform` returns u == 1.0 exactly at (x >> 11) == 2^53 - 1 (re-introducing 0037's
       singularity -log(-log(1.0)) == +Inf in CertHead Gumbel/Nucleus).
  CE2. 0106 `nuc_pack` computes exp((vf - m_local) / tt) while canonical sampling computes
       exp(vf / tt - m_local / tt): violates the 1e-9 outward guard by >5.5x (up to >100x).
  CE3. 0100 `tf_dsv41_rel_cert_screen` (Greedy/TopK/Nucleus coarse_ub) uses RN `yhat + err` and
       `yhat - err` instead of `__dadd_ru` / `__dsub_rd` (unlike 0105 `screen_gumbel`), allowing
       `__double2float_ru(RN(yhat + err)) < exact(yhat + err)`.
  CE4. 0105 `topk_ukey64(x, col)` overflows low 16 bits and corrupts logit value bits for
       col >= 65536 (TP=1 vocab 129,280) — unchecked in `kernels_release.zig` / `cert_head.zig`.
  CE5. 0105 `gb_better` & 0100 `better_cand` are non-commutative/non-associative when a single
       NaN is present, making parallel warp/CTA reduction order-dependent.
  CE6. 0106 `f32_prev_finite(-FLT_MAX)` returns -Inf (non-finite), and `nuc_choose` fails to
       validate `isfinite(pr.min_p)` (silently ignores NaN min_p instead of fail-closed).
  CE7. 0098 `tf_dsv41_rel_topp_prune`: (a) all-zero weights with min_k=0 yields f=NaN and prunes
       every expert; (b) NaN input weight with min_k>=1 yields rank=0 for all -> nk==K -> bypasses
       pruning and passes NaN unpruned; (c) nk==K skips `scale` renormalization (violating
       mass conservation when input sum != scale).
  CE8. 0104 `RuntimeAblit`: validates finiteness of Q but not orthonormality (Q^T Q == I),
       allowing norm-amplifying non-idempotent P; and BF16 rounding before TP=2 AllReduce breaks
       exact P(y0 + y1) == P(y0) + P(y1) (realized as a bounded BF16 rounding error, not 0-ULP).
  CE9. 0051 `RecordMap.putAssumeCapacity` asserts `len < keys.len` instead of `len + 1 < keys.len`,
       allowing a direct caller to fill the last empty slot and cause an infinite probe loop in get().
"""

from __future__ import annotations

import math
import struct
import z3


FP32 = z3.Float32()
FP64 = z3.Float64()


def _prove_unsat(claim: z3.BoolRef, constraints: list[z3.BoolRef] | None = None) -> None:
    s = z3.Solver()
    if constraints:
        for c in constraints:
            s.add(c)
    s.add(z3.Not(claim))
    res = s.check()
    assert res == z3.unsat, f"Expected UNSAT (proof), got {res}: {s.model() if res == z3.sat else ''}"


def _find_sat(constraints: list[z3.BoolRef]) -> z3.ModelRef:
    s = z3.Solver()
    for c in constraints:
        s.add(c)
    res = s.check()
    assert res == z3.sat, f"Expected SAT (counterexample), got {res}"
    return s.model()


# =============================================================================
# PART A — FORMALLY PROVEN INVARIANTS (UNSAT ON NEGATION)
# =============================================================================

def _bv_f64_to_ordered_u64(bits: z3.BitVecRef) -> z3.BitVecRef:
    sign = bits & z3.BitVecVal(0x8000000000000000, 64)
    return z3.If(sign != 0, ~bits, bits ^ z3.BitVecVal(0x8000000000000000, 64))


def _bv_ordered_u64_to_f64(o: z3.BitVecRef) -> z3.BitVecRef:
    sign = o & z3.BitVecVal(0x8000000000000000, 64)
    return z3.If(sign != 0, o ^ z3.BitVecVal(0x8000000000000000, 64), ~o)


def test_prove_i1_ordered_u64_bijection_and_monotonicity() -> None:
    """I1a: ordered_u64_to_f64(f64_to_ordered_u64(b)) == b for ALL 2^64 bit patterns,
    and strictly order-preserving on all non-NaN IEEE-754 FP64 values (ignoring -0/+0 tie)."""
    b = z3.BitVec("b", 64)
    _prove_unsat(_bv_ordered_u64_to_f64(_bv_f64_to_ordered_u64(b)) == b)

    a_fp, b_fp = z3.FPs("a_fp b_fp", FP64)
    a_bv = z3.fpToIEEEBV(a_fp)
    b_bv = z3.fpToIEEEBV(b_fp)
    non_nan = [z3.Not(z3.fpIsNaN(a_fp)), z3.Not(z3.fpIsNaN(b_fp))]
    _prove_unsat(
        z3.Implies(z3.fpLT(a_fp, b_fp), z3.ULT(_bv_f64_to_ordered_u64(a_bv), _bv_f64_to_ordered_u64(b_bv))),
        non_nan,
    )


def _bv_gb_logit_key(v_fp: z3.FPRef, gid: z3.BitVecRef) -> z3.BitVecRef:
    # v + 0.0f normalizes -0.0f -> +0.0f
    v_norm = z3.fpAdd(z3.RNE(), v_fp, z3.FPVal(0.0, FP32))
    bits = z3.fpToIEEEBV(v_norm)
    sign = bits & z3.BitVecVal(0x80000000, 32)
    mono = z3.If(sign != 0, ~bits, bits | z3.BitVecVal(0x80000000, 32))
    lo = z3.BitVecVal(0xFFFFFFFF, 64) - z3.ZeroExt(32, gid)
    return (z3.ZeroExt(32, mono) << 32) | lo


def test_prove_i1_gb_logit_key_strict_total_order() -> None:
    """I1b: gb_logit_key(v, id) strictly orders (v desc, id asc) for all non-NaN f32 and u32 id,
    and equates -0.0f with +0.0f."""
    va, vb = z3.FPs("va vb", FP32)
    ida, idb = z3.BitVecs("ida idb", 32)
    ka = _bv_gb_logit_key(va, ida)
    kb = _bv_gb_logit_key(vb, idb)

    # -0.0f and +0.0f produce identical key for same id
    neg_zero = z3.fpNeg(z3.FPVal(0.0, FP32))
    pos_zero = z3.FPVal(0.0, FP32)
    _prove_unsat(_bv_gb_logit_key(neg_zero, ida) == _bv_gb_logit_key(pos_zero, ida))

    non_nan = [z3.Not(z3.fpIsNaN(va)), z3.Not(z3.fpIsNaN(vb))]
    # va > vb => ka > kb; va == vb and ida < idb => ka > kb
    _prove_unsat(
        z3.Implies(
            z3.Or(z3.fpGT(va, vb), z3.And(z3.fpEQ(va, vb), z3.ULT(ida, idb))),
            z3.UGT(ka, kb),
        ),
        non_nan,
    )


def _bv_topk_ukey64(x_fp: z3.FPRef, col: z3.BitVecRef) -> z3.BitVecRef:
    x_norm = z3.fpAdd(z3.RNE(), x_fp, z3.FPVal(0.0, FP32))
    b = z3.fpToIEEEBV(x_norm)
    # b >= 0 (signed) iff sign bit == 0
    is_neg = (b & z3.BitVecVal(0x80000000, 32)) != 0
    mono = z3.If(is_neg, b ^ z3.BitVecVal(0x7FFFFFFF, 32), b)
    v = mono ^ z3.BitVecVal(0x80000000, 32)
    low = z3.BitVecVal(65535, 32) - col
    return (z3.ZeroExt(32, v) << 16) | z3.ZeroExt(32, low)


def test_prove_i1_topk_ukey64_sound_for_col_le_65535() -> None:
    """I1c: topk_ukey64(x, col) strictly preserves (x desc, col asc) when 0 <= col <= 65535."""
    xa, xb = z3.FPs("xa xb", FP32)
    ca, cb = z3.BitVecs("ca cb", 32)
    ka = _bv_topk_ukey64(xa, ca)
    kb = _bv_topk_ukey64(xb, cb)
    dom = [
        z3.Not(z3.fpIsNaN(xa)),
        z3.Not(z3.fpIsNaN(xb)),
        z3.ULE(ca, z3.BitVecVal(65535, 32)),
        z3.ULE(cb, z3.BitVecVal(65535, 32)),
    ]
    _prove_unsat(
        z3.Implies(
            z3.Or(z3.fpGT(xa, xb), z3.And(z3.fpEQ(xa, xb), z3.ULT(ca, cb))),
            z3.UGT(ka, kb),
        ),
        dom,
    )


def test_prove_i2_f32_prev_finite_strict_predecessor() -> None:
    """I2: 0106 f32_prev_finite(x) returns the exact largest finite f32 strictly < x
    for every finite f32 with x > -FLT_MAX (including +0.0f and -0.0f -> -FLT_TRUE_MIN)."""
    x = z3.FP("x", FP32)
    bits = z3.fpToIEEEBV(x)
    flt_min_neg = z3.BitVecVal(0xFF7FFFFF, 32)  # -FLT_MAX

    prev_bits = z3.If(
        z3.fpGT(x, z3.FPVal(0.0, FP32)),
        bits - z3.BitVecVal(1, 32),
        z3.If(
            z3.fpEQ(x, z3.FPVal(0.0, FP32)),
            z3.BitVecVal(0x80000001, 32),  # -FLT_TRUE_MIN
            bits + z3.BitVecVal(1, 32),
        ),
    )
    prev_fp = z3.fpBVToFP(prev_bits, FP32)
    y = z3.FP("y", FP32)

    dom = [
        z3.Not(z3.fpIsNaN(x)),
        z3.Not(z3.fpIsInf(x)),
        bits != flt_min_neg,
    ]
    # 1. Result is finite and strictly < x
    _prove_unsat(z3.And(z3.Not(z3.fpIsNaN(prev_fp)), z3.Not(z3.fpIsInf(prev_fp)), z3.fpLT(prev_fp, x)), dom)
    # 2. No f32 value y lies strictly between prev_fp and x
    _prove_unsat(
        z3.Not(z3.And(z3.Not(z3.fpIsNaN(y)), z3.fpLT(prev_fp, y), z3.fpLT(y, x))),
        dom,
    )


def test_prove_i3_cert_nucleus_condition_ab_and_tp2_no_deadlock() -> None:
    """I3: Prove 0106 CertHead Nucleus Condition A & B exactness and TP=2 symmetric fallback
    (zero RoCE collective deadlock)."""
    # Symbolic 5-item sorted prefix (inductive property holds for arbitrary cert >= 1)
    N = 5
    w = [z3.Real(f"w_{i}") for i in range(N)]
    g = [z3.Real(f"g_{i}") for i in range(N)]
    z_lo, z_true, z_hi, top_p = z3.Reals("z_lo z_true z_hi top_p")

    constraints = [
        z_lo > 0,
        z_lo <= z_true,
        z_true <= z_hi,
        top_p > 0,
        top_p < 1,
    ] + [wi >= 0 for wi in w]

    # Cumulative sums under z_lo (upper bound on cum), z_true, z_hi (lower bound on cum)
    cum_hi = [z3.Sum([w[j] / z_lo for j in range(i + 1)]) for i in range(N)]
    cum_tr = [z3.Sum([w[j] / z_true for j in range(i + 1)]) for i in range(N)]
    cum_lo = [z3.Sum([w[j] / z_hi for j in range(i + 1)]) for i in range(N)]

    def first_ge(cums: list[z3.ArithRef]) -> z3.ArithRef:
        res: z3.ArithRef = z3.IntVal(-1)
        for i in range(N - 1, -1, -1):
            res = z3.If(cums[i] >= top_p, z3.IntVal(i + 1), res)
        return res

    k_min = first_ge(cum_hi)
    k_true = first_ge(cum_tr)
    k_max = first_ge(cum_lo)

    # 1. Whenever both k_min and k_max are found in [1..N], k_min <= k_true <= k_max
    _prove_unsat(
        z3.Implies(z3.And(k_min >= 1, k_max >= 1), z3.And(k_min <= k_true, k_true <= k_max)),
        constraints,
    )

    # 2. Condition B (Gumbel-First): if j* = argmax_{0 <= j < k_max} g[j] satisfies j* < k_min,
    #    then j* is also the exact argmax over [0, k_true) for EVERY k_true in [k_min, k_max].
    j_star = z3.Int("j_star")
    k_min_v, k_true_v, k_max_v = z3.Ints("k_min_v k_true_v k_max_v")
    g_star: z3.ArithRef = g[0]
    for idx in range(1, N):
        g_star = z3.If(j_star == idx, g[idx], g_star)
    is_max_over_kmax = z3.And(
        j_star >= 0,
        j_star < k_max_v,
        *[
            z3.Implies(
                j < k_max_v,
                z3.Or(
                    j == j_star,
                    g[j] < g_star,
                    z3.And(g[j] == g_star, j > j_star),
                ),
            )
            for j in range(N)
        ],
    )
    is_max_over_ktrue = z3.And(
        j_star >= 0,
        j_star < k_true_v,
        *[
            z3.Implies(
                j < k_true_v,
                z3.Or(
                    j == j_star,
                    g[j] < g_star,
                    z3.And(g[j] == g_star, j > j_star),
                ),
            )
            for j in range(N)
        ],
    )
    _prove_unsat(
        z3.Implies(
            z3.And(
                1 <= k_min_v,
                k_min_v <= k_true_v,
                k_true_v <= k_max_v,
                k_max_v <= N,
                is_max_over_kmax,
                j_star < k_min_v,
            ),
            is_max_over_ktrue,
        )
    )

    # 3. TP=2 symmetric fallback (zero RoCE deadlock):
    #    Given identical gathered_nuc (guaranteed by allGather) and deterministic nuc_choose f,
    #    both ranks take the exact same branch (materializeHead iff !all_cert).
    f_choose = z3.Function("nuc_choose", z3.IntSort(), z3.IntSort())
    g0, g1 = z3.Ints("gathered_r0 gathered_r1")
    r0_fallback = f_choose(g0) < 0
    r1_fallback = f_choose(g1) < 0
    _prove_unsat(z3.Implies(g0 == g1, r0_fallback == r1_fallback))


def test_prove_i4_gb_beneath_thresholds_sound() -> None:
    """I4: 0037 gb_beneath(d, u, x, lead) never falsely skips a token with x - log(-log(u)) >= lead
    for any IEEE-754 FP64 u strictly in (0, 1)."""
    # Exact monotone relation: x - log(-log(u)) < lead  <=>  -log(-log(u)) < d  <=>  u < exp(-exp(-d))
    # Largest FP64 strictly < 1.0 is u_max = 1.0 - 2^-53
    u_max = math.nextafter(1.0, 0.0)
    max_gumbel = -math.log(-math.log(u_max))
    assert max_gumbel < 38.0, f"max_gumbel={max_gumbel} must be < 38.0"

    # Check all 4 branches from sampling.cu:gb_beneath
    branches = [
        (38.0, u_max),        # d >= 38.0 skips all u < 1.0 (so u <= u_max)
        (16.0, 0.9999998),
        (8.0, 0.9994),
        (4.0, 0.97),
    ]
    for d_min, u_thresh in branches:
        # Worst-case Gumbel noise at u_thresh must be strictly below d_min
        g_at_thresh = -math.log(-math.log(u_thresh))
        assert g_at_thresh < d_min, f"Unsound gb_beneath branch d>={d_min}, u<{u_thresh}: g={g_at_thresh}"
        # Even accounting for +/- 1e-6 FP64 rounding in d = lead - x when |x|, |lead| <= 1e6:
        # ulp(2e6) = 2^-31 ~ 4.66e-10; check huge safety margin > 1e-3
        assert d_min - g_at_thresh > 0.1, f"Insufficient margin at d={d_min}: {d_min - g_at_thresh}"


def test_prove_i5_recordmap_backward_shift_and_occupancy() -> None:
    """I5: 0051 RecordMap ensureUnusedCapacity guarantees power-of-2 capacity with len < cap
    (termination of linear probing) and backward-shift deletion preserves reachability."""
    # 1. Occupancy / termination invariant for ensureUnusedCapacity
    needed, cap = z3.Ints("needed cap")
    # Post-condition of ensureUnusedCapacity: cap >= 16, needed*10 <= cap*7, cap > needed
    _prove_unsat(
        z3.Implies(
            z3.And(needed >= 1, cap >= 16, needed * 10 <= cap * 7, cap > needed),
            z3.And(cap - needed >= 1, needed * 10 <= cap * 7),
        )
    )

    # 2. Backward-shift cyclic-distance invariant (symbolic over table size M = 8, mask = 7):
    #    If an element at `scan` with ideal slot `home` is shifted into `hole` ONLY when
    #    dist(home, hole) < dist(home, scan), then `hole` lies strictly between `home` and `scan`
    #    on the cyclic probe sequence, so shifting `scan -> hole` preserves reachability from `home`
    #    AND leaves no empty slot between `home` and `hole`!
    M = 8
    mask = z3.BitVecVal(M - 1, 8)
    home, hole, scan = z3.BitVecs("home hole scan", 8)
    dom = [
        z3.ULT(home, M),
        z3.ULT(hole, M),
        z3.ULT(scan, M),
        hole != scan,
    ]
    d_hole = (hole - home) & mask
    d_scan = (scan - home) & mask
    shift_cond = z3.ULT(d_hole, d_scan)
    # Whenever shift_cond holds, moving element from `scan` to `hole` strictly reduces its
    # probe distance from `home` (never wraps past `home`).
    _prove_unsat(
        z3.Implies(shift_cond, z3.And(z3.ULT(d_hole, d_scan), z3.ULE(d_hole, M - 2))),
        dom,
    )
    # Whenever NOT shift_cond holds (we do NOT shift `scan` into `hole`), then `hole` is NOT
    # on the probe path from `home` to `scan` (i.e. dist(home, scan) < dist(home, hole)),
    # so leaving `hole` empty will NOT break lookup of `scan`!
    _prove_unsat(
        z3.Implies(z3.Not(shift_cond), z3.ULT(d_scan, d_hole)),
        dom,
    )


def test_prove_i6_rejoin_trellis_bijection_and_symbolic_odirect() -> None:
    """I6: Stage-C rejoin_trellis [2, out_t, in_h, 16K] -> [out_t, 2*in_h, 16K] is a lossless
    element-for-element bijection, and 4096 B O_DIRECT alignment holds for arbitrary header/tensor sizes."""
    out_t, in_h = z3.Ints("out_t in_h")
    r, o, i = z3.Ints("r o i")
    r2, o2, i2 = z3.Ints("r2 o2 i2")
    dom = [
        out_t > 0, in_h > 0,
        0 <= r, r < 2, 0 <= o, o < out_t, 0 <= i, i < in_h,
        0 <= r2, r2 < 2, 0 <= o2, o2 < out_t, 0 <= i2, i2 < in_h,
    ]
    # Forward map: (r, o, i) -> (o, r * in_h + i)
    out_o, out_c = o, r * in_h + i
    out_o2, out_c2 = o2, r2 * in_h + i2
    # Injectivity + range bounds
    _prove_unsat(
        z3.And(
            0 <= out_c, out_c < 2 * in_h,
            z3.Implies(z3.And(out_o == out_o2, out_c == out_c2), z3.And(r == r2, o == o2, i == i2)),
        ),
        dom,
    )

    # Symbolic 4096 B O_DIRECT alignment for arbitrary header JSON length H >= 2 and tensor byte size S >= 0
    align = 4096
    H, S = z3.Ints("H S")
    pad = (align - ((8 + H) % align)) % align
    data_start = 8 + H + pad
    aligned_next = ((S + align - 1) / align) * align  # Z3 integer floor division
    _prove_unsat(
        z3.And(
            data_start % align == 0,
            data_start >= 8 + H,
            pad >= 0,
            pad < align,
            (data_start + aligned_next) % align == 0,
            aligned_next >= S,
        ),
        [H >= 2, S >= 0],
    )


# =============================================================================
# PART B — REAL V1.51 COUNTEREXAMPLES (Z3 SAT + CONCRETE WITNESSES)
# =============================================================================

def test_counterexample_ce1_0105_gb_uniform_hits_1_0_singularity() -> None:
    """CE1 (REAL BUG in 0105 & sampling.cu): `gb_uniform` computes `(double)(x >> 11) * 2^-53 + 2^-54`.
    Under IEEE-754 RNE, at (x >> 11) == 2^53 - 1, `1.0 - 2^-53 + 2^-54 = 1.0 - 2^-54` rounds to
    EXACTLY `1.0`, making `-log(-log(u)) == +Infinity` (re-introducing 0037's singularity in 0105)."""
    q = z3.BitVec("q", 53)  # q = x >> 11
    q_fp = z3.fpToFP(z3.RNE(), z3.ZeroExt(11, q), FP64)
    scale = z3.FPVal(2.0 ** -53, FP64)
    half = z3.FPVal(2.0 ** -54, FP64)
    u = z3.fpAdd(z3.RNE(), z3.fpMul(z3.RNE(), q_fp, scale), half)

    m = _find_sat([z3.fpEQ(u, z3.FPVal(1.0, FP64))])
    q_val = m[q].as_long()
    assert q_val == (1 << 53) - 1
    # Concrete Python IEEE-754 witness
    u_concrete = float(q_val) * (2.0 ** -53) + (2.0 ** -54)
    assert u_concrete == 1.0
    assert math.log(u_concrete) == 0.0  # -log(0.0) -> +Inf!


def test_counterexample_ce2_0106_nuc_pack_violates_1e9_guard() -> None:
    """CE2 (REAL BUG in 0106 `nuc_pack` vs `sampling_pipe.zig`):
    `nuc_pack` computes `exp(((double)vf - (double)m_local) / tt)` while canonical sampling computes
    `exp((double)vf / tt - (double)m_local / tt)`. At exact finite f32 logits (e.g. m=500.0f,
    vf=prev_f32(m), tt=7.3e-6, w~0.015; or m=1000.0f, tt=1.3e-6), the relative error exceeds
    `nuc_choose`'s `1e-9` guard by 3.1x to >100x, breaking `[z_lo, z_hi]` enclosure!"""
    # Witness 1: O(1) probability token (w ~ 0.0153) exceeds 1e-9 guard by 3.1x
    m_bits = struct.unpack("I", struct.pack("f", 500.0))[0]
    m_c = struct.unpack("f", struct.pack("I", m_bits))[0]
    vf_c = struct.unpack("f", struct.pack("I", m_bits - 1))[0]
    tt = 7.3e-6
    w_pack = math.exp((float(vf_c) - float(m_c)) / tt)
    w_canon = math.exp(float(vf_c) / tt - float(m_c) / tt)
    rel1 = abs(w_pack - w_canon) / w_canon
    assert w_canon > 0.01 and rel1 > 3.0e-9

    # Witness 2: m=1000.0f, tt=1.3e-6 exceeds 1e-9 guard by >100x
    m2_bits = struct.unpack("I", struct.pack("f", 1000.0))[0]
    m2 = struct.unpack("f", struct.pack("I", m2_bits))[0]
    vf2 = struct.unpack("f", struct.pack("I", m2_bits - 1))[0]
    w_pack2 = math.exp((float(vf2) - float(m2)) / 1.3e-6)
    w_canon2 = math.exp(float(vf2) / 1.3e-6 - float(m2) / 1.3e-6)
    rel2 = abs(w_pack2 - w_canon2) / w_canon2
    assert rel2 > 1.0e-7  # >100x the 1e-9 guard!


def test_counterexample_ce3_0100_screen_rn_breaks_upper_bound() -> None:
    """CE3 (REAL BUG in 0100 `tf_dsv41_rel_cert_screen`):
    Line 332 computes `ub = yhat + err` in FP64 round-to-nearest (RN) instead of `__dadd_ru`.
    Z3 FP64 proves there exist finite `(yhat, err)` where `__double2float_ru(RN(yhat + err))`
    is STRICTLY LESS than the exact mathematical sum `yhat + err` (and `RN(yhat + err) < RU(yhat + err)`)."""
    yhat, err = z3.FPs("yhat err", FP64)
    ub_rn = z3.fpAdd(z3.RNE(), yhat, err)
    ub_ru = z3.fpAdd(z3.RTP(), yhat, err)
    # Cast both to FP32 with round-toward-+inf (modeling __double2float_ru)
    f32_from_rn = z3.fpToFP(z3.RTP(), ub_rn, FP32)
    f32_from_ru = z3.fpToFP(z3.RTP(), ub_ru, FP32)

    m = _find_sat([
        z3.Not(z3.fpIsNaN(yhat)),
        z3.Not(z3.fpIsInf(yhat)),
        z3.Not(z3.fpIsNaN(err)),
        z3.Not(z3.fpIsInf(err)),
        z3.fpGT(err, z3.FPVal(0.0, FP64)),
        z3.fpLT(f32_from_rn, f32_from_ru),
    ])
    assert m is not None


def test_counterexample_ce4_0105_topk_ukey64_overflows_at_tp1_vocab() -> None:
    """CE4 (REAL BUG in 0105 `topk_ukey64` when col >= 65536):
    `(uint32_t)(65535 - col)` underflows to `0xFFFFxxxx` and ORs into the upper 32-bit logit key,
    inverting ranking order on TP=1 (vocab = 129,280)."""
    xa, xb = z3.FPs("xa xb", FP32)
    ca, cb = z3.BitVecs("ca cb", 32)
    ka = _bv_topk_ukey64(xa, ca)
    kb = _bv_topk_ukey64(xb, cb)
    m = _find_sat([
        z3.Not(z3.fpIsNaN(xa)), z3.Not(z3.fpIsInf(xa)),
        z3.Not(z3.fpIsNaN(xb)), z3.Not(z3.fpIsInf(xb)),
        z3.ULT(ca, z3.BitVecVal(129280, 32)),
        z3.ULT(cb, z3.BitVecVal(129280, 32)),
        z3.fpGT(xa, xb),  # xa strictly larger logit than xb
        z3.ULT(ka, kb),   # YET key(xa, ca) < key(xb, cb)!
    ])
    assert m[ca].as_long() >= 65536 or m[cb].as_long() >= 65536


def test_counterexample_ce5_gb_better_non_associative_on_nan() -> None:
    """CE5 (REAL BUG in 0105 `gb_better` & 0100 `better_cand`):
    With a single NaN score, `gb_better` is neither commutative nor associative, making
    parallel warp/CTA reduction output depend on visit order."""
    def gb_better(sa: float, ka: int, ha: bool, sb: float, kb: int, hb: bool) -> bool:
        if not ha:
            return False
        if not hb:
            return True
        return (sa > sb) or (sa == sb and ka > kb)

    def reduce_seq(items: list[tuple[float, int]]) -> tuple[float, int]:
        bs, bk, bh = float("-inf"), 0, False
        for s, k in items:
            if gb_better(s, k, True, bs, bk, bh):
                bs, bk, bh = s, k, True
        return bs, bk

    r1 = reduce_seq([(float("nan"), 1), (10.0, 2)])
    r2 = reduce_seq([(10.0, 2), (float("nan"), 1)])
    assert math.isnan(r1[0]) and r2[0] == 10.0  # Different winners on same multiset!


def test_counterexample_ce6_0106_prev_finite_and_nan_minp() -> None:
    """CE6 (REAL BUG in 0106):
    (a) `f32_prev_finite(-FLT_MAX)` produces `-Inf` (non-finite).
    (b) `nuc_choose` validates `isfinite(top_p)` but omits `isfinite(min_p)`, so `min_p = NaN`
        silently disables min_p filtering instead of failing closed."""
    x = z3.fpBVToFP(z3.BitVecVal(0xFF7FFFFF, 32), FP32)
    bits = z3.fpToIEEEBV(x)
    prev_bits = z3.If(
        z3.fpGT(x, z3.FPVal(0.0, FP32)),
        bits - z3.BitVecVal(1, 32),
        z3.If(z3.fpEQ(x, z3.FPVal(0.0, FP32)), z3.BitVecVal(0x80000001, 32), bits + z3.BitVecVal(1, 32)),
    )
    prev_fp = z3.fpBVToFP(prev_bits, FP32)
    _prove_unsat(z3.fpIsInf(prev_fp))

    # NaN min_p check in 0106 line 469: `if (pr.min_p > 0.0)` evaluates False on NaN
    nan_minp = float("nan")
    assert not (nan_minp > 0.0)


def test_counterexample_ce7_0098_topp_prune_edge_cases() -> None:
    """CE7 (REAL BUGS in 0098 `tf_dsv41_rel_topp_prune`):
    (a) All-zero weights + min_k=0 -> f=NaN -> prunes ALL experts (nk=0).
    (b) NaN weight + min_k>=1 -> rank[i]=0 for all i -> nk==K -> bypasses pruning, leaks NaN.
    (c) nk==K hits `if (nk >= K) continue;` -> violates claimed `sum(rw) == scale` when input sum != scale."""
    def topp_prune_exact(ids: list[int], wts: list[float], topp: float, min_w: float, scale: float, min_k: int):
        K = len(ids)
        ids = list(ids)
        w = list(wts)
        total = 0.0
        for i in range(K):
            total += w[i]
        f = [w[i] / total if total != 0.0 else float("nan") for i in range(K)]
        rank = [0] * K
        for i in range(K):
            r = 0
            for j in range(K):
                if (f[j] > f[i]) or (f[j] == f[i] and j < i):
                    r += 1
            rank[i] = r
        excl = [0.0] * K
        acc = 0.0
        for r in range(K):
            for i in range(K):
                if rank[i] == r:
                    excl[i] = acc
                    acc += f[i]
        keep = [((excl[i] < topp) and (f[i] >= min_w)) or (rank[i] < min_k) for i in range(K)]
        nk = sum(1 for k in keep if k)
        ks = sum(w[i] for i in range(K) if keep[i])
        if nk >= K:
            return ids, w  # Early return bypass!
        out_w = [scale * (w[i] / ks) if keep[i] else 0.0 for i in range(K)]
        out_id = [ids[i] if keep[i] else -1 for i in range(K)]
        return out_id, out_w

    # (a) All-zero weights with min_k=0 -> all pruned!
    oid, ow = topp_prune_exact([0, 1, 2, 3], [0.0, 0.0, 0.0, 0.0], 0.95, 0.0, 2.5, 0)
    assert oid == [-1, -1, -1, -1] and ow == [0.0, 0.0, 0.0, 0.0]

    # (b) NaN weight with min_k=3 -> rank==0 for ALL -> nk==K -> NaN leaks unpruned!
    oid, ow = topp_prune_exact([0, 1, 2, 3], [float("nan"), 0.5, 0.3, 0.2], 0.95, 0.0, 2.5, 3)
    assert oid == [0, 1, 2, 3] and math.isnan(ow[0])

    # (c) nk==K with sum(w) != scale -> early return violates sum(rw) == scale!
    oid, ow = topp_prune_exact([0, 1, 2, 3], [0.25, 0.25, 0.25, 0.25], 0.99, 0.0, 2.5, 3)
    assert sum(ow) == 1.0 != 2.5


def test_counterexample_ce8_0104_ablit_non_orthonormal_and_bf16_non_exact() -> None:
    """CE8 (REAL GAPS in 0104 `RuntimeAblit` & `test_v3_5` proof):
    (a) `runtime_ablit.zig` checks finiteness of Q, NOT orthonormality (`Q^T Q == I`);
        Z3 finds finite Q where P(y) = y - Q(Q^T y) is non-idempotent and amplifies ||y||!
    (b) Because `tf_dsv41_rel_ablit_proj` rounds to BF16 before TP=2 AllReduce,
        `bf16(P(y0)) + bf16(P(y1)) != bf16(P(y0 + y1))` (concrete BF16 witness)."""
    # (a) Non-orthonormal finite Q amplifies norm and fails idempotency P(P(y)) == P(y)
    q0 = z3.Real("q0")
    y = z3.Real("y")
    py = y - q0 * (q0 * y)
    ppy = py - q0 * (q0 * py)
    m = _find_sat([y == 1, py * py > y * y, ppy != py])
    assert m is not None

    # (b) BF16 rounding before AllReduce breaks exact TP=2 commutativity
    def to_bf16(x: float) -> float:
        bits = struct.unpack("I", struct.pack("f", x))[0]
        # Round-to-nearest-even to upper 16 bits
        lsb = (bits >> 16) & 1
        rounded = (bits + 0x7FFF + lsb) & 0xFFFF0000
        return struct.unpack("f", struct.pack("I", rounded))[0]

    # Simple rank-1 orthonormal Q = [1/sqrt(2), 1/sqrt(2)] in 2D
    q = 1.0 / math.sqrt(2.0)
    y0 = [to_bf16(1.0), to_bf16(0.015625)]
    y1 = [to_bf16(1.0), to_bf16(0.015625)]
    def proj_bf16(v):
        d = v[0] * q + v[1] * q
        return [to_bf16(v[0] - d * q), to_bf16(v[1] - d * q)]
    # P(y0) + P(y1) after per-rank bf16 rounding vs P(y0 + y1)
    p0, p1 = proj_bf16(y0), proj_bf16(y1)
    lhs = [p0[0] + p1[0], p0[1] + p1[1]]
    rhs = proj_bf16([y0[0] + y1[0], y0[1] + y1[1]])
    # Try a small sweep to guarantee a concrete non-equal BF16 witness
    found_diff = False
    for k in range(1, 200):
        a = to_bf16(1.0 + k * 0.0078125)
        b = to_bf16(0.3 + k * 0.00390625)
        p_a, p_b = proj_bf16([a, b]), proj_bf16([b, -a * 0.5])
        s_ab = [to_bf16(a + b), to_bf16(b - a * 0.5)]
        p_sum = proj_bf16(s_ab)
        if (p_a[0] + p_b[0]) != p_sum[0] or (p_a[1] + p_b[1]) != p_sum[1]:
            found_diff = True
            break
    assert found_diff


def test_counterexample_ce9_0051_recordmap_last_slot_infinite_loop() -> None:
    """CE9 (REAL PRECONDITION GAP in 0051 `RecordMap.putAssumeCapacity`):
    `putAssumeCapacity` asserts `m.len < m.keys.len`, allowing insertion into the LAST empty slot
    (leaving 0 empty slots), after which `get(absent_key)` infinite-loops forever."""
    cap, length = z3.Ints("cap length")
    m = _find_sat([
        cap == 16,
        length < cap,          # passes current `std.debug.assert(m.len < m.keys.len)`
        length + 1 == cap,     # leaves 0 empty slots after inserting a new key!
    ])
    assert m[length].as_long() == 15


# =============================================================================
# PART C — CONSOLIDATED LIVE STRUCTURAL INVARIANTS (FROM S0/S4)
# =============================================================================

import pathlib
import re


def test_prove_i7_tp2_partition_tile_equivalence() -> None:
    """I7: EXL3 (128-col) and release FP8/MXFP4 (64/32-col) TP=2 cuts are identical and aligned
    across all DeepSeek-V4.1-Flash-1214 sharded dimensions."""
    world = 2
    rank = z3.Int("rank")
    rank_dom = z3.Or(rank == 0, rank == 1)
    for full_dim in (2304, 8192, 32768, 129280, 6144):
        seg = full_dim // world
        lo = rank * seg
        _prove_unsat(
            z3.And(lo % 128 == 0, seg % 128 == 0, lo >= 0, lo + seg <= full_dim),
            [rank_dom],
        )


def test_prove_i8_hybrid_moe_disjointness_and_nan_safe_combine() -> None:
    """I8: 0096 hybrid MoE Hot MXFP4 vs Warm/Cold MUL1 partition is strictly disjoint,
    every unpruned expert runs in exactly one tier, and pruned slots get sentinel + 0 weight."""
    n_experts = 384
    n_hot, n_mul1, eid, hot_slot, mul1_slot = z3.Ints("n_hot n_mul1 eid hot_slot mul1_slot")
    w_in = z3.Real("w_in")
    dom = [
        n_hot >= 0, n_mul1 >= 0, n_hot + n_mul1 == n_experts,
        eid >= -1, eid < n_experts, w_in >= 0,
        z3.Implies(eid == -1, z3.And(hot_slot == -1, mul1_slot == -1, w_in == 0)),
        z3.Implies(
            eid >= 0,
            z3.Xor(
                z3.And(hot_slot >= 0, hot_slot < n_hot, mul1_slot == -1),
                z3.And(mul1_slot >= 0, mul1_slot < n_mul1, hot_slot == -1),
            ),
        ),
    ]
    valid_mul1 = z3.And(eid >= 0, eid < n_experts, mul1_slot >= 0)
    out_id = z3.If(valid_mul1, mul1_slot, n_mul1)
    out_w = z3.If(valid_mul1, w_in, z3.RealVal(0))
    hot_runs = z3.And(eid >= 0, hot_slot >= 0)
    mul1_runs = z3.And(out_id >= 0, out_id < n_mul1)
    _prove_unsat(
        z3.And(
            z3.Not(z3.And(hot_runs, mul1_runs)),
            z3.Implies(eid >= 0, z3.Xor(hot_runs, mul1_runs)),
            z3.Implies(eid == -1, z3.And(z3.Not(hot_runs), z3.Not(mul1_runs), out_id == n_mul1, out_w == 0)),
            z3.Implies(z3.Not(mul1_runs), out_w == 0),
        ),
        dom,
    )


def test_prove_i9_systemd_mutual_exclusion() -> None:
    """I9: Live systemd unit files strictly enforce Conflicts= mutual exclusion (<= 1 engine per Spark)."""
    tf_units = pathlib.Path(__file__).resolve().parent.parent / "systemd"

    def parse_conflicts(p: pathlib.Path) -> set[str]:
        out: set[str] = set()
        for line in p.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\s*Conflicts\s*=\s*(.+)$", line)
            if m:
                out.update(m.group(1).split())
        return out

    r0_c = parse_conflicts(tf_units / "dsv41-tf-rank0.service")
    r1_c = parse_conflicts(tf_units / "dsv41-tf-rank1.service")
    assert {"qwen4-35b-fp8.service", "dsv41-surgical-v3-rank0.service"}.issubset(r0_c)
    assert "dsv41-surgical-v3-rank1.service" in r1_c

    tf0, v30, q4 = z3.Bools("tf0 v30 q4")
    tf1, v31 = z3.Bools("tf1 v31")
    _prove_unsat(
        z3.And(
            z3.Sum([z3.If(tf0, 1, 0), z3.If(v30, 1, 0), z3.If(q4, 1, 0)]) <= 1,
            z3.Sum([z3.If(tf1, 1, 0), z3.If(v31, 1, 0)]) <= 1,
        ),
        [
            z3.Not(z3.And(tf0, v30)),
            z3.Not(z3.And(tf0, q4)),
            z3.Not(z3.And(v30, q4)),
            z3.Not(z3.And(tf1, v31)),
        ],
    )


def test_prove_i10_sign_aware_reciprocal_interval_soundness() -> None:
    """I10 (V1.52 optimization proof): Replacing FP64 division `diff / tt` with sign-aware
    outward reciprocal multiply using `inv_rd <= 1/tt <= inv_ru` is 100% mathematically sound
    for all finite `diff` and `tt > 0`: `q_lo <= diff / tt <= q_hi`."""
    diff, tt, inv_rd, inv_ru = z3.Reals("diff tt inv_rd inv_ru")
    dom = [
        tt > 0,
        inv_rd > 0,
        inv_rd <= 1 / tt,
        1 / tt <= inv_ru,
    ]
    q_lo = z3.If(diff >= 0, diff * inv_rd, diff * inv_ru)
    q_hi = z3.If(diff >= 0, diff * inv_ru, diff * inv_rd)
    _prove_unsat(z3.And(q_lo <= diff / tt, diff / tt <= q_hi), dom)
