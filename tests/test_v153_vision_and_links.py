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
