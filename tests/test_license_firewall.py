"""
TensorFold-Surgical (`dsv41-tensorfold-a`) — Clean-Room Apache-2.0 License Firewall Tests
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Files that legitimately mention AGPL-3.0 / vcruz305 solely to state the ban policy
POLICY_ALLOWLIST = {
    "NOTICE",
    "PLAN_A.md",
    "PLAN_A_V2.md",
    "PLAN_A_V3.md",
    "PLAN_V1_54.md",
    "PLAN_V1_55.md",
    "PLAN_V2.md",
    "hf-release/README.md",
    "README.md",
    "tests/test_license_firewall.py",
}

FORBIDDEN_PATTERNS = [
    re.compile(r"\bAGPL\b", re.IGNORECASE),
    re.compile(r"Affero\s+General\s+Public\s+License", re.IGNORECASE),
    re.compile(r"vcruz305/vllm-exl3", re.IGNORECASE),
    re.compile(r"recipe/patches/vllm-exl3", re.IGNORECASE),
    re.compile(r"GNU\s+GENERAL\s+PUBLIC\s+LICENSE\s+Version\s+3", re.IGNORECASE),
]

REQUIRED_NOTICE_TOKENS = [
    "Apache License, Version 2.0",
    "ashhart/TensorFold",
    "83b5b7f186570f74066f31454b43f499d54a8628",
    "MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks",
    "e3eaf5b8cb457a5b75f7026ab5e35ddb33951dc6",
    "MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks",
    "jayleaton/deepseek-v41-tensorfold-spark",
    "hecisaza",
    "mlc-ai/xgrammar",
    "v0.2.8",
    "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "turboderp-org/exllamav3",
    "diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000",
    "libjpeg-turbo",
    "libwebp",
]


def _iter_project_files():
    for path in sorted(PROJECT_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        if "__pycache__/" in rel or rel.endswith(".pyc"):
            continue
        yield path, rel


def test_zero_agpl_contamination() -> None:
    """Every code, patch, script, config, and test file must be 100% free of AGPL-3.0."""
    violations: list[str] = []
    for path, rel in _iter_project_files():
        if rel in POLICY_ALLOWLIST or rel.startswith("reports/"):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for pat in FORBIDDEN_PATTERNS:
            m = pat.search(text)
            if m:
                violations.append(f"{rel}: matched forbidden pattern {pat.pattern!r} ({m.group(0)!r})")
    assert not violations, "Clean-room AGPL-3.0 firewall violations:\n" + "\n".join(violations)


def test_notice_complete_and_permissive() -> None:
    """NOTICE must exist and list every required Apache-2.0 / MIT / BSD-3-Clause attribution."""
    notice = (PROJECT_ROOT / "NOTICE").read_text(encoding="utf-8")
    missing = [tok for tok in REQUIRED_NOTICE_TOKENS if tok not in notice]
    assert not missing, f"NOTICE is missing required attribution tokens: {missing}"


def test_upstream_patch_pin_integrity() -> None:
    """Verify exact 103 pinned MiaAI upstream patches (92 v1.4.2 + 11 v1.5.2 cherry-picks) match UPSTREAM_PIN.json SHA-256."""
    pin_path = PROJECT_ROOT / "upstream" / "UPSTREAM_PIN.json"
    assert pin_path.is_file(), "upstream/UPSTREAM_PIN.json missing"
    pin = json.loads(pin_path.read_text(encoding="utf-8"))

    assert pin["tensorfold"]["ref"] == "83b5b7f186570f74066f31454b43f499d54a8628"
    assert pin["miaai_2x_sparks"]["ref"] == "e3eaf5b8cb457a5b75f7026ab5e35ddb33951dc6"
    assert pin["xgrammar"]["commit"] == "97787376faee5ed8466cfad57c99855e4ce2f6aa"
    assert pin["upstream_patch_count"] == 103

    patches_dir = PROJECT_ROOT / "upstream" / "patches-upstream"
    patch_files = sorted(patches_dir.glob("*.patch"))
    assert len(patch_files) == 103, f"Expected 103 upstream patches, found {len(patch_files)}"

    cherry_picks = [94, 96, 100, 105, 108, 109, 114, 115, 116, 117, 118]
    expected_numbers = (
        [f"{i:04d}-" for i in range(1, 89)]
        + [f"{i:04d}-" for i in range(90, 94)]
        + [f"{i:04d}-" for i in cherry_picks]
    )
    actual_prefixes = [p.name[:5] for p in patch_files]
    assert actual_prefixes == expected_numbers, f"Unexpected upstream patch prefix set: {actual_prefixes}"

    pinned_hashes = pin["patches_sha256"]
    assert len(pinned_hashes) == 103
    for p in patch_files:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        assert pinned_hashes.get(p.name) == digest, f"SHA-256 mismatch for {p.name}"


def test_surgical_and_147_patch_and_helper_pin_integrity() -> None:
    """Verify SHA-256 pinning for patches-surgical (15), patches-upstream-147 (4), and helpers_sha256."""
    pin = json.loads((PROJECT_ROOT / "upstream" / "UPSTREAM_PIN.json").read_text(encoding="utf-8"))

    # Surgical 0094..0108 (exact 15 patches)
    assert pin["patches_surgical_count"] == 15
    surg_dir = PROJECT_ROOT / "patches-surgical"
    surg_files = sorted(surg_dir.glob("*.patch"))
    assert len(surg_files) == 15, f"Expected 15 surgical patches, found {len(surg_files)}"
    surg_hashes = pin["patches_surgical_sha256"]
    assert len(surg_hashes) == 15
    for p in surg_files:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        assert surg_hashes.get(p.name) == digest, f"SHA-256 mismatch for surgical patch {p.name}"

    # Selective TensorFold 1.4.7 ports (Apache-2.0, exact 4 patches)
    ports = pin["tensorfold_1_4_7_ports"]
    assert ports["license"] == "Apache-2.0"
    assert ports["patch_count"] == 4
    p147_dir = PROJECT_ROOT / "upstream" / "patches-upstream-147"
    p147_files = sorted(p147_dir.glob("*.patch"))
    assert len(p147_files) == 4, f"Expected 4 TensorFold 1.4.7 port patches, found {len(p147_files)}"
    p147_map = {entry["patch"]: entry for entry in ports["ports"]}
    assert len(p147_map) == 4
    for p in p147_files:
        entry = p147_map.get(p.name)
        assert entry is not None, f"Missing UPSTREAM_PIN entry for {p.name}"
        assert entry["license"] == "Apache-2.0"
        assert entry["upstream_commits"], f"Missing upstream_commits for {p.name}"
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        assert entry["sha256"] == digest, f"SHA-256 mismatch for 1.4.7 port {p.name}"

    # Helpers SHA-256 (including vision_encoder.py)
    helpers = pin["helpers_sha256"]
    assert "tools/vision/vision_encoder.py" in helpers
    for rel, expected_sha in helpers.items():
        fpath = PROJECT_ROOT / "upstream" / rel
        assert fpath.is_file(), f"Missing pinned helper: upstream/{rel}"
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert digest == expected_sha, f"SHA-256 mismatch for helper upstream/{rel}"


def test_v156_upstream_ports_pin_integrity() -> None:
    """Verify SHA-256 pinning for V1.56 ports (1 combined patch, 8 upstream commits, Apache-2.0)."""
    pin = json.loads((PROJECT_ROOT / "upstream" / "UPSTREAM_PIN.json").read_text(encoding="utf-8"))
    v156 = pin["tensorfold_v156_ports"]
    assert v156["license"] == "Apache-2.0"
    assert v156["patch_count"] == 1
    pdir = PROJECT_ROOT / "upstream" / "patches-v156"
    files = sorted(pdir.glob("*.patch"))
    assert len(files) == 1, f"Expected 1 V1.56 port patch, found {len(files)}"
    entry = v156["ports"][0]
    assert entry["patch"] == files[0].name
    assert len(entry["upstream_commits"]) >= 8
    digest = hashlib.sha256(files[0].read_bytes()).hexdigest()
    assert entry["sha256"] == digest, "SHA-256 mismatch for V1.56 port patch"


def test_v155_opt_in_perf_flags_default_off() -> None:
    """Engine-level V1.55 opt-in flags stay default-off in patch 0004; DRAFT_AUTOSKIP stays off everywhere.
    TF_DSV41_CUDA_FUSE_DEC=1 was promoted in launcher/systemd units after passing 7/7 parity, M6-4 19/20, and 30m c=4 soak."""
    p4 = (PROJECT_ROOT / "upstream" / "patches-upstream-147" / "0004-dsv41-cuda-engram-fuse-dec.patch").read_text(encoding="utf-8")
    assert "+    cuda_fuse_dec: bool = false," in p4
    assert 'value(bool, "TF_DSV41_CUDA_FUSE_DEC", get("TF_DSV41_CUDA_FUSE_DEC"), false)' in p4

    for rel in ("scripts/launch_tf_tp2.sh", "systemd/dsv41-tf-rank0.service", "systemd/dsv41-tf-rank1.service"):
        txt = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert "TF_DSV41_DRAFT_AUTOSKIP=1" not in txt, f"{rel} must not enable TF_DSV41_DRAFT_AUTOSKIP=1 by default"
        assert "TF_DSV41_DRAFT_AUTOSKIP=2" not in txt, f"{rel} must not enable TF_DSV41_DRAFT_AUTOSKIP=2 by default"
    for rel in ("systemd/dsv41-tf-rank0.service", "systemd/dsv41-tf-rank1.service"):
        txt = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert "-e TF_DSV41_CUDA_FUSE_DEC=1" in txt, f"{rel} should enable promoted TF_DSV41_CUDA_FUSE_DEC=1"
    launch_txt = (PROJECT_ROOT / "scripts/launch_tf_tp2.sh").read_text(encoding="utf-8")
    assert 'CUDA_FUSE_DEC="${CUDA_FUSE_DEC:-1}"' in launch_txt

def test_v157_upstream_ports_pin_integrity() -> None:
    """Verify SHA-256 pinning for V1.57 ports (1 combined patch from MiaAI v1.6.1, 11 upstream commits, Apache-2.0)."""
    pin = json.loads((PROJECT_ROOT / "upstream" / "UPSTREAM_PIN.json").read_text(encoding="utf-8"))
    v157 = pin["tensorfold_v157_ports"]
    assert v157["license"] == "Apache-2.0"
    assert v157["patch_count"] == 1
    assert v157["source_ref"] == "1035d447827b390a0c5e188dbb744d1b74265940"
    assert len(v157["upstream_commits"]) >= 11
    pdir = PROJECT_ROOT / "upstream" / "patches-v157"
    files = sorted(pdir.glob("*.patch"))
    assert len(files) == 1, f"Expected 1 V1.57 port patch, found {len(files)}"
    entry = v157["ports"][0]
    assert entry["patch"] == files[0].name
    digest = hashlib.sha256(files[0].read_bytes()).hexdigest()
    assert entry["sha256"] == digest, "SHA-256 mismatch for V1.57 port patch"


def test_v157_patch_count_and_vision_adaptive() -> None:
    """Verify V1.57 launcher/units enable KV_SPLIT=1, 2.0/1.5 floors, PF_WS_FLOOR_GIB=2.0, VISION_ADAPTIVE_TOKENS=1 and remove PREFILL_ROWS."""
    r0 = (PROJECT_ROOT / "systemd" / "dsv41-tf-rank0.service").read_text(encoding="utf-8")
    r1 = (PROJECT_ROOT / "systemd" / "dsv41-tf-rank1.service").read_text(encoding="utf-8")
    sh = (PROJECT_ROOT / "scripts" / "launch_tf_tp2.sh").read_text(encoding="utf-8")
    ve = (PROJECT_ROOT / "upstream" / "tools" / "vision" / "vision_encoder.py").read_text(encoding="utf-8")
    for txt in (r0, r1):
        assert "dsv41-tf-surgical:v1.57" in txt
        assert "TF_DSV41_KV_SPLIT=1" in txt
        assert "TF_DSV41_FLOOR_GIB=2.0" in txt
        assert "TF_DSV41_FLOOR_HARD_GIB=1.5" in txt
        assert "TF_DSV41_PF_WS_FLOOR_GIB=2.0" in txt
        assert "TF_DSV41_PREFILL_ROWS=2048" not in txt
        assert "TF_DSV41_VISION_ADAPTIVE_TOKENS=1" in txt
        assert "TF_DSV41_ABLIT_SCALE=1.0" in txt
        assert "TF_DSV41_CUDA_FUSE_DEC=1" in txt
        assert "TENSORFOLD_TOOL_GRAMMAR=0" in txt
    assert "TF_DSV41_PREFILL=replay" in r0 and "TF_DSV41_PREFILL=replay" in r1
    assert 'IMAGE="${IMAGE:-dsv41-tf-surgical:v1.57}"' in sh
    assert 'TF_DSV41_PREFILL_ROWS' not in sh
    assert 'TF_DSV41_KV_SPLIT=1' in sh
    assert 'TF_DSV41_PF_WS_FLOOR_GIB=2.0' in sh
    assert 'VISION_ADAPTIVE_TOKENS="${VISION_ADAPTIVE_TOKENS:-1}"' in sh
    assert "--adaptive-tokens" in ve
    assert "--adaptive-tokens" in r1
