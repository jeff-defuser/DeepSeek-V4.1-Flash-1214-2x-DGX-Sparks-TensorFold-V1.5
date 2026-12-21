"""
TensorFold-Surgical (`dsv41-tensorfold-a`) — V1.53 Vision Preload, Health & Doc Link Gates
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).
"""

from __future__ import annotations

import ast
import pathlib
import py_compile
import re

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
VISION_SCRIPT = PROJECT_ROOT / "upstream" / "tools" / "vision" / "vision_encoder.py"
LAUNCHER = PROJECT_ROOT / "scripts" / "launch_tf_tp2.sh"
RANK1_UNIT = PROJECT_ROOT / "systemd" / "dsv41-tf-rank1.service"
README = PROJECT_ROOT / "README.md"


def test_readme_local_markdown_links_resolve() -> None:
    """Every local relative markdown link in dsv41-tensorfold-a/README.md must exist."""
    text = README.read_text(encoding="utf-8")
    links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", text)
    missing: list[str] = []
    for target in links:
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        rel = target.split("#", 1)[0]
        if not (PROJECT_ROOT / rel).exists():
            missing.append(rel)
    assert not missing, f"Broken local links in README.md: {missing}"


def test_vision_preload_enabled_before_rank1_uma_allocation() -> None:
    """Launcher and rank 1 unit must preload the vision CUDA context before rank 1 fills UMA."""
    sh = LAUNCHER.read_text(encoding="utf-8")
    r1 = RANK1_UNIT.read_text(encoding="utf-8")

    assert 'VISION_PRELOAD="${VISION_PRELOAD:-1}"' in sh
    assert 'VISION_IDLE_UNLOAD_S="${VISION_IDLE_UNLOAD_S:-30}"' in sh
    assert "-e VISION_PRELOAD=1" in r1
    assert "--idle-unload-s 30" in r1

    # Ordering invariant: rank 1 unit waits for vision port :18950 before starting dsv41-tf.
    vision_pos = r1.index("dsv41-tf-vision")
    wait_pos = r1.index("sport = :18950")
    engine_pos = r1.index("ExecStart=/usr/bin/docker run --rm --name dsv41-tf")
    assert vision_pos < wait_pos < engine_pos


def test_vision_encoder_compiles_and_classifies_cuda_infra_errors() -> None:
    """vision_encoder.py must syntax-check cleanly and fail-closed on CUDA OOM / failed preload."""
    py_compile.compile(str(VISION_SCRIPT), doraise=True)
    source = VISION_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source)

    # Extract _is_cuda_infra_error and _ping_healthy cleanly without importing torch/PIL.
    wanted = {"_is_cuda_infra_error", "_ping_healthy"}
    funcs = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {f.name for f in funcs} == wanted

    class FakeMediaError(ValueError):
        pass

    class FakeTooManyRows(ValueError):
        pass

    class FakeOOM(RuntimeError):
        pass

    class FakeAcceleratorError(RuntimeError):
        pass

    class FakeCuda:
        OutOfMemoryError = FakeOOM

    class FakeTorch:
        cuda = FakeCuda
        AcceleratorError = FakeAcceleratorError

    ns: dict[str, object] = {
        "os": __import__("os"),
        "torch": FakeTorch,
        "MediaError": FakeMediaError,
        "TooManyRows": FakeTooManyRows,
        "_cuda_ready": False,
        "_cuda_error": None,
    }
    mod = ast.Module(body=funcs, type_ignores=[])
    exec(compile(mod, str(VISION_SCRIPT), "exec"), ns)

    is_infra = ns["_is_cuda_infra_error"]
    ping_healthy = ns["_ping_healthy"]

    assert is_infra(FakeOOM("CUDA out of memory")) is True
    assert is_infra(FakeAcceleratorError("cuDevicePrimaryCtxRetain")) is True
    assert is_infra(RuntimeError("CUDA error: out of memory")) is True
    assert is_infra(FakeMediaError("bad image")) is False
    assert is_infra(FakeTooManyRows("too many rows")) is False
    assert is_infra(ValueError("between 1 and 50 images")) is False

    # Ping health fails closed on recorded CUDA error or unready preload.
    ns["os"].environ["VISION_PRELOAD"] = "1"
    ns["_cuda_ready"] = False
    ns["_cuda_error"] = None
    assert ping_healthy() is False

    ns["_cuda_ready"] = True
    assert ping_healthy() is True

    ns["_cuda_error"] = "CUDA error: out of memory"
    assert ping_healthy() is False

    # Verify ping reply when unhealthy does not equal {"ok":true} (matched by 0087 vision_sidecar.zig).
    assert 'b\'{"ok":false,"error":"cuda_unavailable"}\'' in source


def test_vision_embed_cache_lru_pin_disable_and_namespace() -> None:
    """EmbedCache must bound host RAM via LRU, protect pinned entries, support 0=off, and key by config+index."""
    source = VISION_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source)

    wanted_fns = {"_parse_cache_bytes", "_compute_cache_namespace"}
    wanted_cls = {"EmbedCache"}
    nodes = [
        node for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in wanted_fns)
        or (isinstance(node, ast.ClassDef) and node.name in wanted_cls)
    ]
    assert len(nodes) == 3

    from collections import OrderedDict
    import hashlib
    import json
    import os
    import tempfile
    import threading

    ns: dict[str, object] = {
        "OrderedDict": OrderedDict,
        "hashlib": hashlib,
        "json": json,
        "os": os,
        "threading": threading,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(VISION_SCRIPT), "exec"), ns)

    parse_mb = ns["_parse_cache_bytes"]
    compute_ns = ns["_compute_cache_namespace"]
    EmbedCache = ns["EmbedCache"]

    assert parse_mb(0) == 0
    assert parse_mb(256) == 256 << 20
    for bad in (-1, True, "256"):
        try:
            parse_mb(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {bad!r}")

    with tempfile.TemporaryDirectory() as tmp:
        idx = pathlib.Path(tmp) / "model.safetensors.index.json"
        idx.write_text('{"weight_map":{"vision.a":"s1.safetensors"}}', encoding="utf-8")
        ns1 = compute_ns({"hidden": 5120, "patch": 14}, tmp)
        ns1_reordered = compute_ns({"patch": 14, "hidden": 5120}, tmp)
        assert ns1 == ns1_reordered
        idx.write_text('{"weight_map":{"vision.a":"s2.safetensors"}}', encoding="utf-8")
        ns2 = compute_ns({"hidden": 5120, "patch": 14}, tmp)
        assert ns1 != ns2

    # Zero capacity disables caching completely.
    off = EmbedCache(0, "ns")
    k0 = off.key(b"abc")
    assert off.put(k0, 10, (1, 1, 1, 1), b"x" * 16, 1) is False
    assert off.acquire(k0) is None

    # LRU + pinning: pinned oldest entry must not be evicted before unpinned newer entry.
    c = EmbedCache(20, "ns")
    ka, kb, kc = c.key(b"img-a"), c.key(b"img-b"), c.key(b"img-c")
    assert c.put(ka, 10, (1, 2, 1, 2), b"A" * 10, 101) is True
    assert c.put(kb, 10, (1, 2, 1, 2), b"B" * 10, 102) is True
    assert c.stats()["resident_bytes"] == 20

    # Pin ka while reading it; inserting kc must evict kb instead of ka.
    ent_a = c.acquire(ka)
    assert ent_a is not None and ent_a[2] == b"A" * 10
    assert c.put(kc, 10, (1, 2, 1, 2), b"C" * 10, 103) is True
    c.release(ka)
    assert c.acquire(kb) is None
    assert c.acquire(ka) is not None
    c.release(ka)
    st = c.stats()
    assert st["resident_bytes"] == 20
    assert st["evictions"] == 1
    assert st["hits"] == 2

    # Oversized entry is rejected without corrupting existing resident entries.
    assert c.put(c.key(b"huge"), 100, (1, 1, 1, 1), b"H" * 21, 999) is False
    assert c.stats()["resident_bytes"] == 20

    # Verify cache lookup runs before measure()/encode() and survives idle unload.
    handle_pos = source.index("def handle(req):")
    fetch_pos = source.index("raw = fetch(r)", handle_pos)
    acquire_pos = source.index("_embed_cache.acquire(ckey)", handle_pos)
    measure_pos = source.index("patches, types, grid = measure(raw)", handle_pos)
    encode_pos = source.index("span, g = encode(patches, types, grid)", handle_pos)
    assert fetch_pos < acquire_pos < measure_pos < encode_pos
    assert "VISION_EMBED_CACHE_MB" in source
    assert "TooManyRows" in source[acquire_pos:measure_pos]
    assert "VISION_EMBED_CACHE_MB=256" in RANK1_UNIT.read_text(encoding="utf-8")
    assert 'VISION_EMBED_CACHE_MB="${VISION_EMBED_CACHE_MB:-256}"' in LAUNCHER.read_text(encoding="utf-8")
