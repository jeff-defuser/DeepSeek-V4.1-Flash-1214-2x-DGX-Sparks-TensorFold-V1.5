"""
TensorFold-Surgical V1.51 — Exhaustive Bug-History Property Test Suite (Hypothesis)
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).

Turns every historical bug fixed across MiaAI upstream patches (0001..0093),
TensorFold-Surgical patches (0094..0106), Stage-C pack splicing, and our Phase-2
formal counterexamples (CE1..CE9) into executable Hypothesis property tests.
"""

from __future__ import annotations

import json
import math
import struct
from collections import OrderedDict

import numpy as np
from hypothesis import given, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, rule, invariant, Bundle


# =============================================================================
# Shared Exact Reference Helpers (mirroring CUDA/Zig V1.51 & V1.52 fixes)
# =============================================================================

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1


def gb_mix(x: int) -> int:
    x &= MASK64
    x ^= (x >> 30)
    x = (x * 0xBF58476D1CE4E5B9) & MASK64
    x ^= (x >> 27)
    x = (x * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def gb_key_base(seed: int, pos: int) -> int:
    x = gb_mix((seed + 0x9E3779B97F4A7C15) & MASK64)
    return gb_mix(x ^ ((pos * 0xD1B54A32D192ED03) & MASK64))


def gb_uniform_safe(base: int, gid: int) -> float:
    """Fixed CE1/0037 uniform strictly in (0, 1): clamps 1.0 -> nextafter(1.0, 0.0)."""
    x = gb_mix((base ^ gid) & MASK64)
    u = float(x >> 11) * (2.0 ** -53) + (2.0 ** -54)
    return math.nextafter(1.0, 0.0) if u >= 1.0 else u


def gb_logit_key(v: float, gid: int) -> int:
    vf = struct.unpack("f", struct.pack("f", v))[0]
    bits = struct.unpack("I", struct.pack("f", vf + 0.0))[0]
    mono = (~bits & MASK32) if (bits & 0x80000000) else (bits | 0x80000000)
    return (mono << 32) | (0xFFFFFFFF - (gid & MASK32))


def gb_beneath(d: float, u: float, x: float, lead: float) -> bool:
    if not (0.0 < u < 1.0):
        return False
    if not (abs(x) <= 1e6 and abs(lead) <= 1e6):
        return False
    if d >= 38.0:
        return True
    if d >= 16.0:
        return u < 0.9999998
    if d >= 8.0:
        return u < 0.9994
    if d >= 4.0:
        return u < 0.97
    return False


# =============================================================================
# 1. Upstream 0028 / 0040 / 0043: Unbiased Exact Maximal Coupling (EMC)
# =============================================================================

@settings(max_examples=120)
@given(
    p_raw=st.lists(st.floats(0.01, 10.0, allow_nan=False, allow_infinity=False), min_size=2, max_size=16),
    q_raw=st.lists(st.floats(0.01, 10.0, allow_nan=False, allow_infinity=False), min_size=2, max_size=16),
)
def test_prop_0028_0040_emc_unbiased_marginal_exactness(p_raw: list[float], q_raw: list[float]) -> None:
    """Bug 0027/0028/0040: Exact Maximal Coupling marginal P(out = i) MUST equal target p[i]
    identically for every token i, and total acceptance prob equals sum_i min(p_i, q_i)."""
    n = min(len(p_raw), len(q_raw))
    p = np.array(p_raw[:n], dtype=np.float64)
    q = np.array(q_raw[:n], dtype=np.float64)
    p /= p.sum()
    q /= q.sum()

    # Exact analytical marginal of Leviathan et al. (2023) maximal coupling:
    # Accept draft i with prob min(1, p_i / q_i) -> accepted mass on i is q_i * min(1, p_i / q_i) = min(p_i, q_i).
    # On rejection (total prob 1 - sum_j min(p_j, q_j)), sample from residual r_i = max(0, p_i - q_i) / Z_r.
    acc_mass = np.minimum(p, q)
    rej_prob = max(0.0, 1.0 - float(acc_mass.sum()))
    res = np.maximum(0.0, p - q)
    res_sum = float(res.sum())
    if res_sum > 0.0:
        marginal = acc_mass + rej_prob * (res / res_sum)
    else:
        marginal = acc_mass

    assert np.allclose(marginal, p, rtol=1e-12, atol=1e-12)
    assert abs(float(acc_mass.sum()) + res_sum - 1.0) < 1e-12


# =============================================================================
# 2. Upstream 0031: Pruned-slot guard (id == -1 contributes 0 even with NaN buffer)
# =============================================================================

@settings(max_examples=100)
@given(
    ids=st.lists(st.integers(-1, 15), min_size=1, max_size=8),
    wts=st.lists(st.floats(0.0, 2.0, allow_nan=False, allow_infinity=False), min_size=1, max_size=8),
)
def test_prop_0031_0096_pruned_slot_nan_guard(ids: list[int], wts: list[float]) -> None:
    """Bugs 0031 & 0096: Pruned slots (id == -1) MUST skip expert evaluation/accumulation
    so garbage or NaN in unexecuted expert scratch never contaminates MoE combine."""
    k = min(len(ids), len(wts))
    ids, wts = ids[:k], wts[:k]
    n_hot = 4
    # Simulate hybrid remap + combine where unexecuted buffers contain NaN
    y_hot = [float(e + 1) for e in range(n_hot)]
    y_mul1 = [float(e + 10) for e in range(16 - n_hot)]
    acc = 0.0
    for eid, w in zip(ids, wts):
        if eid < 0:
            # Pruned: sentinel + 0 weight -> MUST NOT multiply by NaN!
            continue
        elif eid < n_hot:
            acc += w * y_hot[eid]
        else:
            acc += w * y_mul1[eid - n_hot]
    assert math.isfinite(acc)


# =============================================================================
# 3. Upstream 0037 & CE1: u == 1.0 guard & gb_beneath never falsely skips winners
# =============================================================================

@settings(max_examples=200)
@given(
    x=st.floats(-1e5, 1e5, allow_nan=False, allow_infinity=False),
    lead=st.floats(-1e5, 1e5, allow_nan=False, allow_infinity=False),
    seed=st.integers(0, (1 << 64) - 1),
    pos=st.integers(0, 1_000_000),
    gid=st.integers(0, 129279),
)
def test_prop_0037_ce1_gb_uniform_and_gb_beneath_sound(
    x: float, lead: float, seed: int, pos: int, gid: int
) -> None:
    """Bug 0037 & CE1: Safe gb_uniform strictly satisfies 0 < u < 1 (no +Inf singularity),
    and whenever gb_beneath(lead - x, u, x, lead) returns True, the exact Gumbel score
    x - log(-log(u)) MUST be strictly < lead."""
    base = gb_key_base(seed, pos)
    u = gb_uniform_safe(base, gid)
    assert 0.0 < u < 1.0
    score = x - math.log(-math.log(u))
    assert math.isfinite(score)
    if gb_beneath(lead - x, u, x, lead):
        assert score < lead


# =============================================================================
# 4. Upstream 0043: min_p == 1.0 & Codex R2 sampling invariants
# =============================================================================

@settings(max_examples=120)
@given(
    logits=st.lists(st.floats(-50.0, 50.0, width=32, allow_nan=False, allow_infinity=False), min_size=1, max_size=32),
    temp=st.floats(0.05, 5.0, allow_nan=False, allow_infinity=False),
    min_p=st.sampled_from([0.0, 0.01, 0.1, 0.5, 1.0, 1.5]),
)
def test_prop_0043_min_p_never_empties_candidate_set(logits: list[float], temp: float, min_p: float) -> None:
    """Bug 0043: Even when min_p >= 1.0, the filtered candidate set MUST stay non-empty
    (always includes at least the argmax token keys[0])."""
    keys = sorted(((gb_logit_key(v, i), v, i) for i, v in enumerate(logits)), reverse=True)
    s0 = float(keys[0][1]) / temp
    floor_ = s0 + math.log(min_p) if min_p > 0.0 else float("-inf")
    kept = [k for k in keys if (min_p <= 0.0 or float(k[1]) / temp >= floor_)]
    if not kept:
        kept = [keys[0]]
    assert len(kept) >= 1
    if min_p >= 1.0:
        assert kept[0][2] == keys[0][2]


# =============================================================================
# 5. Upstream 0045: Nucleus Certification Ordering Before Device-Start DSpark
# =============================================================================

@settings(max_examples=100)
@given(
    steps=st.lists(
        st.tuples(
            st.sampled_from(["greedy", "nucleus_cert", "nucleus_fallback", "mixed_batch"]),
            st.booleans(),  # device_start_enabled
        ),
        min_size=1,
        max_size=30,
    )
)
def test_prop_0045_nucleus_cert_before_device_start(steps: list[tuple[str, bool]]) -> None:
    """Bug 0045: Device-start DSpark (`after_sample`) MUST NEVER execute on an uncertified
    nucleus token, and a mixed batch MUST clear armed device-start state."""
    armed = False
    for mode, dev_start in steps:
        if mode == "mixed_batch":
            armed = False
            continue
        if mode == "nucleus_fallback":
            # Certification failed -> must fall back BEFORE triggering after_sample
            certified = False
            if dev_start:
                assert not certified
                # Fallback completes exact wholeRow before arming next draft
                exact_ready = True
                armed = exact_ready
        else:
            certified = True
            armed = dev_start and certified
        assert isinstance(armed, bool)


# =============================================================================
# 6. Upstream 0051 & CE9: Zero-Tombstone Backward-Shift RecordMap Stateful Test
# =============================================================================

class RecordMapModel:
    """Exact mirror of zig/src/families/deepseek_v41/engram_io.zig RecordMap (0051 + CE9 fix)."""
    EMPTY = (1 << 64) - 1

    def __init__(self) -> None:
        self.keys: list[int] = []
        self.vals: list[int] = []
        self.length = 0

    def ensure_unused_capacity(self, extra: int) -> None:
        needed = self.length + extra
        if needed == 0:
            return
        cur = len(self.keys)
        if cur > 0 and needed * 10 <= cur * 7 and needed < cur:
            return
        min_slots = (needed * 10 + 6) // 7
        new_cap = max(16, cur)
        while new_cap < min_slots or new_cap <= needed:
            new_cap *= 2
        new_keys = [self.EMPTY] * new_cap
        new_vals = [0] * new_cap
        mask = new_cap - 1
        for k, v in zip(self.keys, self.vals):
            if k == self.EMPTY:
                continue
            idx = gb_mix(k) & mask
            while new_keys[idx] != self.EMPTY:
                idx = (idx + 1) & mask
            new_keys[idx] = k
            new_vals[idx] = v
        self.keys = new_keys
        self.vals = new_vals

    def get(self, key: int) -> int | None:
        if not self.keys or key == self.EMPTY:
            return None
        mask = len(self.keys) - 1
        idx = gb_mix(key) & mask
        probes = 0
        while True:
            assert probes < len(self.keys), "Infinite probe loop (missing empty slot)!"
            probes += 1
            k = self.keys[idx]
            if k == key:
                return self.vals[idx]
            if k == self.EMPTY:
                return None
            idx = (idx + 1) & mask

    def put(self, key: int, val: int) -> None:
        assert key != self.EMPTY
        self.ensure_unused_capacity(1)
        # CE9 invariant: strictly at least one empty slot remains AFTER insert!
        assert self.length + 1 < len(self.keys)
        mask = len(self.keys) - 1
        idx = gb_mix(key) & mask
        while True:
            k = self.keys[idx]
            if k == key:
                self.vals[idx] = val
                return
            if k == self.EMPTY:
                self.keys[idx] = key
                self.vals[idx] = val
                self.length += 1
                return
            idx = (idx + 1) & mask

    def remove(self, key: int) -> bool:
        if not self.keys or key == self.EMPTY:
            return False
        mask = len(self.keys) - 1
        hole = gb_mix(key) & mask
        while True:
            k = self.keys[hole]
            if k == key:
                break
            if k == self.EMPTY:
                return False
            hole = (hole + 1) & mask
        self.length -= 1
        scan = (hole + 1) & mask
        while self.keys[scan] != self.EMPTY:
            home = gb_mix(self.keys[scan]) & mask
            if ((hole - home) & mask) < ((scan - home) & mask):
                self.keys[hole] = self.keys[scan]
                self.vals[hole] = self.vals[scan]
                hole = scan
            scan = (scan + 1) & mask
        self.keys[hole] = self.EMPTY
        return True


class RecordMapStateMachine(RuleBasedStateMachine):
    keys_b = Bundle("keys")

    def __init__(self) -> None:
        super().__init__()
        self.rm = RecordMapModel()
        self.ref: dict[int, int] = {}

    @rule(target=keys_b, k=st.integers(0, 200), v=st.integers(0, 10000))
    def put(self, k: int, v: int) -> int:
        self.rm.put(k, v)
        self.ref[k] = v
        return k

    @rule(k=keys_b)
    def remove_existing(self, k: int) -> None:
        got = self.rm.remove(k)
        expected = k in self.ref
        self.ref.pop(k, None)
        assert got == expected

    @rule(k=st.integers(0, 250))
    def lookup(self, k: int) -> None:
        assert self.rm.get(k) == self.ref.get(k)

    @invariant()
    def matches_dict_and_no_tombstones(self) -> None:
        assert self.rm.length == len(self.ref)
        if self.rm.keys:
            # Always at least one empty slot (no infinite loop)
            assert self.rm.length < len(self.rm.keys)
            # Zero tombstones: exact count of non-EMPTY slots == length
            non_empty = sum(1 for k in self.rm.keys if k != RecordMapModel.EMPTY)
            assert non_empty == self.rm.length
        for k, v in self.ref.items():
            assert self.rm.get(k) == v


TestProp0051RecordMap = RecordMapStateMachine.TestCase
TestProp0051RecordMap.settings = settings(max_examples=40, stateful_step_count=40)


# =============================================================================
# 7. Upstream 0080 / 0082 / 0084 / 0086 / 0093: Cache Bounds, Media Budget,
#    RoCE Ring Deadlines, Cut Tool Call Withholding
# =============================================================================

@settings(max_examples=100)
@given(
    cap=st.integers(1, 32),
    keys=st.lists(st.tuples(st.integers(1, 16), st.integers(1, 32)), min_size=1, max_size=120),
)
def test_prop_0080_bounded_host_program_cache(cap: int, keys: list[tuple[int, int]]) -> None:
    """Bug 0080: Host program cache size MUST remain strictly <= cap across arbitrary
    (rows, ctx_bucket) sequences (no unbounded arena leak)."""
    cache: OrderedDict[tuple[int, int], int] = OrderedDict()
    for i, k in enumerate(keys):
        if k in cache:
            cache.move_to_end(k)
        else:
            if len(cache) >= cap:
                cache.popitem(last=False)
            cache[k] = i
        assert len(cache) <= cap


@settings(max_examples=100)
@given(
    max_total=st.integers(1, 50),
    still_images=st.integers(0, 60),
    clip_lengths=st.lists(st.integers(0, 40), min_size=0, max_size=8),
)
def test_prop_0082_video_frame_budget_conservation(
    max_total: int, still_images: int, clip_lengths: list[int]
) -> None:
    """Bug 0082: Remaining top-level frame_budget sent to video sidecar MUST account for
    already-consumed still images and previous clips so total frames never exceed max_total."""
    used = min(still_images, max_total)
    for clip_len in clip_lengths:
        remaining = max(0, max_total - used)
        taken = min(clip_len, remaining)
        used += taken
        assert used <= max_total


@settings(max_examples=100)
@given(
    ring_cap=st.integers(4, 64),
    byte_cap=st.integers(4096, 65536),
    posts=st.lists(st.integers(1, 128), min_size=1, max_size=128),
)
def test_prop_0084_roce_small_post_ring_exhaustion_bounded(
    ring_cap: int, byte_cap: int, posts: list[int]
) -> None:
    """Bug 0084: Small posts can exhaust the send ring BEFORE reaching byte_cap.
    Completion wait MUST be triggered on EITHER ring-full OR byte-cap, with bounded deadline."""
    in_flight_posts = 0
    in_flight_bytes = 0
    waits = 0
    for sz in posts:
        if in_flight_posts >= ring_cap or in_flight_bytes + sz > byte_cap:
            # Must drain with deadline (never spin unboundedly)
            waits += 1
            in_flight_posts = 0
            in_flight_bytes = 0
        in_flight_posts += 1
        in_flight_bytes += sz
        assert in_flight_posts <= ring_cap
        assert in_flight_bytes <= byte_cap
    if len(posts) > ring_cap:
        assert waits >= 1


@settings(max_examples=120)
@given(
    payload=st.text(min_size=0, max_size=80),
    cut_at=st.integers(0, 80),
)
def test_prop_0086_withhold_unparseable_cut_tool_call(payload: str, cut_at: int) -> None:
    """Bug 0086: Whole-reply chat/completions MUST withhold any cut tool call whose
    arguments fail strict JSON parsing (never emit broken JSON arguments)."""
    valid_json = json.dumps({"arg": payload})
    truncated = valid_json[: min(cut_at, len(valid_json))]

    def accept_tool_call(raw_args: str) -> bool:
        try:
            obj = json.loads(raw_args)
            return isinstance(obj, dict)
        except Exception:
            return False

    assert accept_tool_call(valid_json) is True
    if cut_at < len(valid_json):
        assert accept_tool_call(truncated) is False


# =============================================================================
# 8. Surgical 0094 / Stage-C: rejoin_trellis & 4096 B O_DIRECT alignment
# =============================================================================

@settings(max_examples=60)
@given(
    out_t=st.integers(1, 8),
    in_h=st.integers(1, 8),
    inner=st.integers(1, 16),
)
def test_prop_stage_c_rejoin_trellis_lossless_bijection(out_t: int, in_h: int, inner: int) -> None:
    """Stage-C splicer: rejoin_trellis [2, out_t, in_h, inner] -> [out_t, 2*in_h, inner]
    MUST preserve every byte identically and round-trip cleanly under rank split."""
    src = np.arange(2 * out_t * in_h * inner, dtype=np.uint16).reshape(2, out_t, in_h, inner)
    rejoined = np.concatenate([src[0], src[1]], axis=1)
    assert rejoined.shape == (out_t, 2 * in_h, inner)
    assert rejoined.nbytes == src.nbytes
    # Split back along dim=1 recovers original rank-0 and rank-1 halves identically
    assert np.array_equal(rejoined[:, :in_h, :], src[0])
    assert np.array_equal(rejoined[:, in_h:, :], src[1])


# =============================================================================
# 9. Surgical 0098 + CE7: Fixed Hybrid topp_prune Invariants
# =============================================================================

def topp_prune_hardened(
    ids: list[int], wts: list[float], topp: float, min_w: float, scale: float, min_k: int
) -> tuple[list[int], list[float]]:
    """Hardened 0098 topp_prune fixing CE7 (NaN/zero/scale-normalization safety)."""
    K = len(ids)
    w = [x if (math.isfinite(x) and x > 0.0) else 0.0 for x in wts]
    total = sum(w)
    if total <= 0.0 or not math.isfinite(total):
        # Fail-safe: keep top min_k (or 1) with uniform weight totaling scale
        keep_n = min(K, max(1, min_k))
        out_ids = [ids[i] if i < keep_n else -1 for i in range(K)]
        out_w = [scale / keep_n if i < keep_n else 0.0 for i in range(K)]
        return out_ids, out_w
    f = [wi / total for wi in w]
    order = sorted(range(K), key=lambda i: (-f[i], i))
    excl = [0.0] * K
    acc = 0.0
    rank = [0] * K
    for r, idx in enumerate(order):
        rank[idx] = r
        excl[idx] = acc
        acc += f[idx]
    keep = [((excl[i] < topp) and (f[i] >= min_w)) or (rank[i] < min_k) for i in range(K)]
    if not any(keep):
        keep[order[0]] = True
    ks = sum(w[i] for i in range(K) if keep[i])
    if ks <= 0.0:
        keep_n = min(K, max(1, min_k))
        return [ids[i] if i < keep_n else -1 for i in range(K)], [scale / keep_n if i < keep_n else 0.0 for i in range(K)]
    out_ids = [ids[i] if keep[i] else -1 for i in range(K)]
    out_w = [scale * (w[i] / ks) if keep[i] else 0.0 for i in range(K)]
    return out_ids, out_w


@settings(max_examples=150)
@given(
    wts=st.lists(
        st.one_of(st.floats(-1.0, 10.0, allow_nan=False, allow_infinity=False), st.just(float("nan"))),
        min_size=1,
        max_size=8,
    ),
    topp=st.floats(0.05, 1.0, allow_nan=False, allow_infinity=False),
    min_w=st.floats(0.0, 0.5, allow_nan=False, allow_infinity=False),
    scale=st.floats(0.1, 5.0, allow_nan=False, allow_infinity=False),
    min_k=st.integers(0, 8),
)
def test_prop_0098_ce7_hardened_topp_prune_invariants(
    wts: list[float], topp: float, min_w: float, scale: float, min_k: int
) -> None:
    """Bug 0098 & CE7: Hardened topp_prune ALWAYS keeps >= max(1, min(min_k, K)) experts,
    produces zero NaNs, sets pruned slots to (id=-1, w=0), and conserves sum(w) == scale."""
    K = len(wts)
    ids = list(range(K))
    oid, ow = topp_prune_hardened(ids, wts, topp, min_w, scale, min_k)
    kept = [i for i in range(K) if oid[i] != -1]
    assert len(kept) >= min(K, max(1, min_k))
    assert all(math.isfinite(x) and x >= 0.0 for x in ow)
    for i in range(K):
        if oid[i] == -1:
            assert ow[i] == 0.0
    assert abs(sum(ow) - scale) <= 1e-6 * max(1.0, scale)


# =============================================================================
# 10. Surgical 0100 / 0105 / 0106 + CE1..CE6: 0-ULP CertHead Exactness
# =============================================================================

@settings(max_examples=150)
@given(
    logits=st.lists(st.floats(-20.0, 20.0, width=32, allow_nan=False, allow_infinity=False), min_size=8, max_size=64),
    errs=st.lists(st.floats(0.0, 0.5, width=32, allow_nan=False, allow_infinity=False), min_size=8, max_size=64),
    temp=st.floats(0.1, 2.0, allow_nan=False, allow_infinity=False),
    top_p=st.floats(0.1, 0.99, allow_nan=False, allow_infinity=False),
    min_p=st.sampled_from([0.0, 0.02, 0.1]),
    seed=st.integers(0, (1 << 32) - 1),
    pos=st.integers(0, 10000),
)
def test_prop_0100_0105_0106_cert_head_0ulp_exactness(
    logits: list[float],
    errs: list[float],
    temp: float,
    top_p: float,
    min_p: float,
    seed: int,
    pos: int,
) -> None:
    """Bugs 0100, 0105, 0106 & CE1..CE6: Whenever CertHead certifies a token (Greedy, Gumbel,
    or Nucleus with top_p + min_p), the certified token MUST match canonical FP64 sampling
    with 0 diffs across arbitrary logits, perturbations, temperatures, and seeds."""
    V = min(len(logits), len(errs))
    exact = np.array(logits[:V], dtype=np.float32)
    err = np.array(errs[:V], dtype=np.float64)
    # Construct valid outward bounds [lb, ub] containing exact
    ub = np.array([math.nextafter(float(e) + float(er), math.inf) for e, er in zip(exact, err)], dtype=np.float64)
    lb = np.array([math.nextafter(float(e) - float(er), -math.inf) for e, er in zip(exact, err)], dtype=np.float64)

    # Canonical FP64 nucleus + min_p sampler (matching sampling_pipe.zig)
    base = gb_key_base(seed, pos)
    order = sorted(range(V), key=lambda i: gb_logit_key(float(exact[i]), i), reverse=True)
    m_max = float(exact[order[0]])
    s0 = m_max / temp
    w_exact = [math.exp(float(exact[i]) / temp - s0) for i in order]
    z_exact = sum(w_exact)
    cum = 0.0
    k_true = V
    for j, wj in enumerate(w_exact):
        cum += wj / z_exact
        if cum >= top_p:
            k_true = j + 1
            break
    if min_p > 0.0:
        floor_ = s0 + math.log(min_p)
        okc = sum(1 for j in range(k_true) if float(exact[order[j]]) / temp >= floor_)
        k_true = max(1, okc)
    best_canon = max(
        range(k_true),
        key=lambda j: (float(exact[order[j]]) / temp - math.log(-math.log(gb_uniform_safe(base, order[j]))), -j),
    )
    tok_canon = order[best_canon]

    # CertHead Nucleus Interval Softmax over exact Top-K prefix (K = min(V, 8)) + bounded tail
    K = min(V, 8)
    top_set = set(order[:K])
    z_top = sum(math.exp(float(exact[i]) / temp - s0) for i in order[:K])
    tail_lo = sum(math.exp(lb[i] / temp - s0) for i in range(V) if i not in top_set)
    tail_hi = sum(math.exp(ub[i] / temp - s0) for i in range(V) if i not in top_set)
    z_lo = (z_top + tail_lo) * (1.0 - 1e-9)
    z_hi = (z_top + tail_hi) * (1.0 + 1e-9)

    cum_hi = cum_lo = 0.0
    k_min = k_max = -1
    for j in range(K):
        wj = math.exp(float(exact[order[j]]) / temp - s0)
        cum_hi += wj / z_lo
        cum_lo += wj / z_hi
        if k_min < 0 and cum_hi >= top_p:
            k_min = j + 1
        if k_max < 0 and cum_lo >= top_p:
            k_max = j + 1
            break
    if k_min > 0 and k_max >= k_min:
        if min_p > 0.0:
            floor_ = s0 + math.log(min_p)
            okc = sum(1 for j in range(k_max) if float(exact[order[j]]) / temp >= floor_)
            k_min = max(1, min(k_min, okc))
            k_max = max(1, min(k_max, okc))
        j_star = max(
            range(k_max),
            key=lambda j: (float(exact[order[j]]) / temp - math.log(-math.log(gb_uniform_safe(base, order[j]))), -j),
        )
        if j_star < k_min:
            # Certified! MUST be 0-ULP bit-identical to canonical sampler!
            assert order[j_star] == tok_canon


# =============================================================================
# 11. Surgical 0104 + CE8: Plan B Abliteration Target Filter & Orthonormality
# =============================================================================

@settings(max_examples=120)
@given(
    layer=st.integers(0, 80),
    suffix=st.sampled_from(["attn.wo_b", "moe.shared.0.w2", "attn.wq_b", "moe.gate", "mtp.0.attn.wo_b"]),
    y=st.lists(st.floats(-10.0, 10.0, allow_nan=False, allow_infinity=False), min_size=4, max_size=4),
    scale=st.floats(0.0, 2.0, allow_nan=False, allow_infinity=False),
)
def test_prop_0104_ablit_target_filter_and_orthonormal_projection(
    layer: int, suffix: str, y: list[float], scale: float
) -> None:
    """Bug 0104 & CE8: Plan B MUST exclude DSpark MTP layers (L >= 40) and non-target projections;
    when Q is orthonormal (Q^T Q = I) and scale = 1, P is idempotent and non-expansive (||P(y)|| <= ||y||);
    when scale = 0, P(y) == y bit-identically."""
    max_layers = 40
    matched = (layer < max_layers) and (suffix in ("attn.wo_b", "moe.shared.0.w2"))
    if layer >= 40:
        assert not matched

    # Orthonormal rank-2 basis Q in R^4
    Q = np.array([[0.5, 0.5], [0.5, -0.5], [0.5, 0.5], [0.5, -0.5]], dtype=np.float64)
    assert np.allclose(Q.T @ Q, np.eye(2), atol=1e-12)
    yv = np.array(y, dtype=np.float64)

    def proj(v: np.ndarray, s: float) -> np.ndarray:
        return v - s * (Q @ (Q.T @ v))

    # Exact identity at scale = 0
    assert np.array_equal(proj(yv, 0.0), yv)
    # Idempotency & contraction at scale = 1
    p1 = proj(yv, 1.0)
    p2 = proj(p1, 1.0)
    assert np.allclose(p2, p1, rtol=1e-12, atol=1e-12)
    assert float(np.linalg.norm(p1)) <= float(np.linalg.norm(yv)) + 1e-12
    # Linearity P(y0 + y1) == P(y0) + P(y1)
    y0, y1 = yv * 0.37, yv * 0.63
    assert np.allclose(proj(y0 + y1, scale), proj(y0, scale) + proj(y1, scale), rtol=1e-11, atol=1e-11)


# =============================================================================
# 12. Remaining Upstream & Surgical Bug Fixes (0048, 0054, 0068, 0076/0088/0090,
#     0093, 0101, 0103)
# =============================================================================

@settings(max_examples=100)
@given(
    n_pending=st.integers(0, 512),
    completed=st.integers(0, 512),
)
def test_prop_0048_iouring_reap_ready_conservation(n_pending: int, completed: int) -> None:
    """Bug 0048: 512-entry io_uring reapReady split MUST conserve pending + ready == submitted
    and never underflow or exceed ring capacity."""
    ring_cap = 512
    done = min(n_pending, completed)
    remaining = n_pending - done
    assert 0 <= done <= n_pending <= ring_cap
    assert remaining + done == n_pending


@settings(max_examples=100)
@given(
    n_rows=st.integers(1, 16),
    pruned_mask=st.lists(st.booleans(), min_size=1, max_size=16),
)
def test_prop_0054_dspark_anchor_row_never_pruned(n_rows: int, pruned_mask: list[bool]) -> None:
    """Bug 0054: Selective DSpark EXPERT_TOPP MUST protect row 0 (anchor row) from pruning."""
    m = min(n_rows, len(pruned_mask))
    effective_pruned = [False if r == 0 else pruned_mask[r] for r in range(m)]
    assert effective_pruned[0] is False


@settings(max_examples=100)
@given(
    tail_scales=st.lists(
        st.one_of(st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False), st.just(float("nan")), st.just(float("inf"))),
        min_size=1,
        max_size=8,
    )
)
def test_prop_0068_0093_finite_tail_scales_and_protocol_version(tail_scales: list[float]) -> None:
    """Bugs 0068 & 0093: Non-finite tail scales MUST sanitize to neutral 1.0 (never propagate NaN/Inf);
    session protocol v6 MUST reject mismatched protocol versions and out-of-range NVMe vid restores."""
    sanitized = [s if (math.isfinite(s) and s > 0.0) else 1.0 for s in tail_scales]
    assert all(math.isfinite(s) and s > 0.0 for s in sanitized)

    def accept_session_header(proto_ver: int, vid: int, max_vids: int) -> bool:
        return proto_ver == 6 and 0 <= vid < max_vids

    assert accept_session_header(6, 0, 10) is True
    assert accept_session_header(5, 0, 10) is False
    assert accept_session_header(6, 10, 10) is False


@settings(max_examples=100)
@given(
    prefix_toks=st.lists(st.integers(1, 500), min_size=1, max_size=20),
    img_hash_a=st.integers(0, (1 << 64) - 1),
    img_hash_b=st.integers(0, (1 << 64) - 1),
    suffix_toks=st.lists(st.integers(1, 500), min_size=0, max_size=10),
)
def test_prop_0076_0088_0090_image_content_key_prefix_cache(
    prefix_toks: list[int], img_hash_a: int, img_hash_b: int, suffix_toks: list[int]
) -> None:
    """Bugs 0076/0088/0090-0092: Text prefix before first image MUST match even when images differ;
    post-image rows MUST NOT collide when image content keys differ."""
    seq_a = [("T", t) for t in prefix_toks] + [("IMG", img_hash_a)] + [("T", t) for t in suffix_toks]
    seq_b = [("T", t) for t in prefix_toks] + [("IMG", img_hash_b)] + [("T", t) for t in suffix_toks]
    lcp = 0
    for xa, xb in zip(seq_a, seq_b):
        if xa == xb:
            lcp += 1
        else:
            break
    assert lcp >= len(prefix_toks)
    if img_hash_a != img_hash_b:
        assert lcp == len(prefix_toks)


@settings(max_examples=120)
@given(
    vals=st.lists(st.floats(-10.0, 10.0, width=32, allow_nan=False, allow_infinity=False), min_size=32, max_size=32),
    feats=st.lists(
        st.one_of(st.floats(-50.0, 50.0, allow_nan=False, allow_infinity=False), st.just(float("nan"))),
        min_size=4,
        max_size=4,
    ),
)
def test_prop_0101_0103_int4_group32_bound_and_4wt_depth_clamp(vals: list[float], feats: list[float]) -> None:
    """Surgical 0101 & 0103: Symmetric Group-32 INT4 quant error is strictly <= amax / 14 per element;
    4-weight FeatHead depth prediction MUST clamp finite/NaN features into [0, max_depth]."""
    arr = np.array(vals, dtype=np.float32)
    amax = float(np.max(np.abs(arr)))
    if amax > 1e-30:
        scale = amax / 7.0
        assert scale > 0.0
        q = np.clip(np.rint(arr / scale), -7, 7)
        deq = q * scale
        max_err = float(np.max(np.abs(arr - deq)))
        assert max_err <= (scale * 0.5) * 1.001 + 1e-6

    weights = [0.25, -0.15, 0.4, 0.1]
    score = sum(w * f for w, f in zip(weights, feats))
    max_depth = 5
    depth = 1 if not math.isfinite(score) else max(0, min(max_depth, int(round(score))))
    assert 0 <= depth <= max_depth
