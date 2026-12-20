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
