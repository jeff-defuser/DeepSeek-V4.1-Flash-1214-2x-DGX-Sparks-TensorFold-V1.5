#!/usr/bin/env python3
"""
TensorFold-Surgical (`dsv41-tensorfold-a`) — Milestone V3-5 Wired NAS Cold Archive (`golden-v2`)
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).

Runs directly on msi (192.168.1.159 -> 192.168.1.196 over wired enP7s7, 0 MB WiFi, 0 sudo)
with all GPU containers stopped.
Streams all Stage-C golden-v2 prepared/stub/assets/eval directories sequentially into
/mnt/llamas/DeepSeek-V4.1-Flash-1214/packs/tensorfold-surgical-v2/ using 16 MiB buffers,
single-pass SHA-256, fsync + POSIX_FADV_DONTNEED on both src and dst fds, exact 100%
st_size verification, SHA256SUMS manifest generation, and post-eviction cold read-back
SHA-256 verification on critical manifests and binary shards.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

SRC_ROOT = pathlib.Path("/home/jeff/models")
DST_ROOT = pathlib.Path("/mnt/llamas/DeepSeek-V4.1-Flash-1214/packs/tensorfold-surgical-v2")
NAS_IP = "192.168.1.196"
BUF_SIZE = 16 * 1024 * 1024        # 16 MiB streaming buffer
EVICT_STRIDE = 512 * 1024 * 1024   # evict page cache every 512 MiB on huge files

# Stage-C golden-v2 runtime directories (Engram & Vision unchanged from S4 tensorfold-surgical/)
ARCHIVE_DIRS = [
    "dsv41-tf-stagec-prepared-r0",
    "dsv41-tf-stagec-prepared-r1",
    "dsv41-tf-stagec-model-stub",
    "dsv41-tf-assets",
]


def read_meminfo() -> dict[str, float]:
    vals: dict[str, int] = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and parts[0].rstrip(":") in ("MemAvailable", "SwapTotal", "SwapFree"):
                vals[parts[0].rstrip(":")] = int(parts[1])
    swap_used_mib = (vals.get("SwapTotal", 0) - vals.get("SwapFree", 0)) / 1024.0
    mem_avail_gib = vals.get("MemAvailable", 0) / 1048576.0
    return {"mem_avail_gib": round(mem_avail_gib, 3), "swap_used_mib": round(swap_used_mib, 3)}


def fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def hash_file_cold(path: pathlib.Path) -> tuple[str, int]:
    """Evict page cache before and after reading back a file to compute true cold SHA-256."""
    h = hashlib.sha256()
    total = 0
    fd = os.open(str(path), os.O_RDONLY)
    try:
        fadvise_dontneed(fd, 0, 0)
        evicted = 0
        while True:
            chunk = os.read(fd, BUF_SIZE)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
            if total - evicted >= EVICT_STRIDE:
                fadvise_dontneed(fd, evicted, total - evicted)
                evicted = total
        fadvise_dontneed(fd, 0, 0)
    finally:
        os.close(fd)
    return h.hexdigest(), total


def stream_copy_and_hash(src: pathlib.Path, dst: pathlib.Path) -> tuple[str, int, bool]:
    """Copy src -> dst sequentially with 16 MiB buffer, single-pass SHA-256, fsync, and DONTNEED."""
    src_size = src.stat().st_size
    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.is_file() and dst.stat().st_size == src_size:
        src_sha, _ = hash_file_cold(src)
        dst_sha, _ = hash_file_cold(dst)
        if src_sha == dst_sha:
            return src_sha, src_size, False

    tmp_dst = dst.with_name(dst.name + ".partial")
    if tmp_dst.exists():
        tmp_dst.unlink()

    h = hashlib.sha256()
    written = 0
    evicted = 0
    src_fd = os.open(str(src), os.O_RDONLY)
    dst_fd = os.open(str(tmp_dst), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        try:
            os.posix_fadvise(src_fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
        except OSError:
            pass
        while True:
            chunk = os.read(src_fd, BUF_SIZE)
            if not chunk:
                break
            h.update(chunk)
            mv = memoryview(chunk)
            off = 0
            while off < len(chunk):
                n = os.write(dst_fd, mv[off:])
                if n <= 0:
                    raise OSError(f"Short write to {tmp_dst}")
                off += n
            written += len(chunk)
            if written - evicted >= EVICT_STRIDE:
                os.fdatasync(dst_fd)
                fadvise_dontneed(src_fd, evicted, written - evicted)
                fadvise_dontneed(dst_fd, evicted, written - evicted)
                evicted = written
        os.fsync(dst_fd)
        fadvise_dontneed(src_fd, 0, 0)
        fadvise_dontneed(dst_fd, 0, 0)
    finally:
        os.close(src_fd)
        os.close(dst_fd)

    if written != src_size:
        tmp_dst.unlink(missing_ok=True)
        raise RuntimeError(f"Size mismatch during copy of {src}: {written} != {src_size}")
    os.replace(str(tmp_dst), str(dst))
    return h.hexdigest(), written, True


def main() -> int:
    # 0. Verify no GPU containers are running on msi (FINDINGS #6)
    running = [
        x for x in subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"], text=True).splitlines()
        if x.strip()
    ]
    if running:
        raise RuntimeError(f"Refusing NAS archive while containers are running on msi: {running}")

    # 1. Verify wired route to NAS (enP7s7, src 192.168.1.159)
    route_out = subprocess.check_output(["ip", "-4", "route", "get", NAS_IP], text=True).strip()
    if "dev enP7s7" not in route_out or "src 192.168.1.159" not in route_out:
        raise RuntimeError(f"Unexpected route to {NAS_IP}: {route_out}")

    nas_usage = shutil.disk_usage("/mnt/llamas")
    nas_free_gib = round(nas_usage.free / (1024**3), 2)
    if nas_free_gib <= 500.0:
        raise RuntimeError(f"/mnt/llamas free space too low: {nas_free_gib} GiB")

    mem_start = read_meminfo()
    max_swap_mib = mem_start["swap_used_mib"]
    min_mem_avail_gib = mem_start["mem_avail_gib"]

    DST_ROOT.mkdir(parents=True, exist_ok=True)
    t_all_start = time.monotonic()

    per_dir_stats: dict[str, dict] = {}
    all_entries: list[tuple[str, str, int]] = []
    copied_bytes_total = 0
    total_bytes = 0
    total_files = 0
    bin_candidates: dict[str, list[tuple[int, str, str]]] = {}

    for dname in ARCHIVE_DIRS:
        sdir = SRC_ROOT / dname
        ddir = DST_ROOT / dname
        if not sdir.is_dir():
            raise RuntimeError(f"Missing source directory: {sdir}")
        files = sorted(p for p in sdir.rglob("*") if p.is_file())
        t_dir = time.monotonic()
        dir_bytes = 0
        dir_copied_bytes = 0
        dir_skipped = 0
        bin_candidates[dname] = []

        for idx, sf in enumerate(files, 1):
            rel_in_dir = sf.relative_to(sdir).as_posix()
            rel_full = f"{dname}/{rel_in_dir}"
            df = ddir / rel_in_dir
            sha, sz, was_copied = stream_copy_and_hash(sf, df)
            dir_bytes += sz
            total_bytes += sz
            total_files += 1
            if was_copied:
                dir_copied_bytes += sz
                copied_bytes_total += sz
            else:
                dir_skipped += 1
            all_entries.append((rel_full, sha, sz))
            if rel_full.endswith(".bin"):
                bin_candidates[dname].append((sz, rel_full, sha))

            m = read_meminfo()
            if m["swap_used_mib"] > max_swap_mib:
                max_swap_mib = m["swap_used_mib"]
            if m["mem_avail_gib"] < min_mem_avail_gib:
                min_mem_avail_gib = m["mem_avail_gib"]

            if sz >= 500 * 1024 * 1024 or idx == len(files):
                elapsed = time.monotonic() - t_dir
                mbps = (dir_copied_bytes / 1e6) / max(elapsed, 1e-3)
                print(
                    f"[v35-archive] {dname}: {idx}/{len(files)} files | "
                    f"{dir_bytes / (1024**3):.2f} GiB | {mbps:.1f} MB/s | "
                    f"MemAvail={m['mem_avail_gib']:.1f} GiB SwapUsed={m['swap_used_mib']:.1f} MiB",
                    flush=True,
                )

        dt_dir = time.monotonic() - t_dir
        per_dir_stats[dname] = {
            "files": len(files),
            "bytes": dir_bytes,
            "gib": round(dir_bytes / (1024**3), 4),
            "copied_bytes": dir_copied_bytes,
            "skipped_identical_files": dir_skipped,
            "elapsed_s": round(dt_dir, 2),
            "throughput_mb_s": round((dir_copied_bytes / 1e6) / max(dt_dir, 1e-3), 2),
        }

    t_copy_elapsed = time.monotonic() - t_all_start

    # 2. Write SHA256SUMS manifest atomically + fsync
    sums_path = DST_ROOT / "SHA256SUMS"
    sums_tmp = DST_ROOT / "SHA256SUMS.partial"
    lines = [f"{sha}  {rel}\n" for rel, sha, _ in all_entries]
    with open(sums_tmp, "w", encoding="utf-8") as f:
        f.writelines(lines)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(sums_tmp), str(sums_path))

    # 3. Verify 100% exact st_size match across all archived files
    size_mismatches: list[str] = []
    for rel, _, expected_sz in all_entries:
        dst_p = DST_ROOT / rel
        if not dst_p.is_file() or dst_p.stat().st_size != expected_sz:
            size_mismatches.append(rel)
    if size_mismatches:
        raise RuntimeError(f"Post-copy st_size mismatches: {size_mismatches[:10]}")

    # 4. Post-POSIX_FADV_DONTNEED cold read-back SHA-256 verification
    entry_map = {rel: (sha, sz) for rel, sha, sz in all_entries}
    readback_targets = [
        "dsv41-tf-stagec-model-stub/surgical_tiers.json",
        "dsv41-tf-stagec-prepared-r0/pack_digest.hex",
        "dsv41-tf-stagec-prepared-r1/pack_digest.hex",
        "dsv41-tf-assets/ablit_piecrust_1214.bin",
        "dsv41-tf-assets/conf_feat_v33.txt",
        "dsv41-tf-assets/rope.bin",
    ]
    # Keep only targets present in entry_map, plus 1 smallest .bin per prepared dir
    readback_targets = [t for t in readback_targets if t in entry_map]
    for bin_dir in ("dsv41-tf-stagec-prepared-r0", "dsv41-tf-stagec-prepared-r1"):
        cands = sorted(bin_candidates[bin_dir], key=lambda t: (t[0], t[1]))
        if not cands:
            raise RuntimeError(f"No .bin files found in {bin_dir}")
        readback_targets.append(cands[0][1])

    t_rb_start = time.monotonic()
    readback_results = []
    readback_bytes_total = 0
    for rel in readback_targets:
        exp_sha, exp_sz = entry_map[rel]
        got_sha, got_sz = hash_file_cold(DST_ROOT / rel)
        match = (got_sha == exp_sha and got_sz == exp_sz)
        readback_bytes_total += got_sz
        readback_results.append({
            "rel_path": rel,
            "bytes": got_sz,
            "expected_sha256": exp_sha,
            "readback_sha256": got_sha,
            "match": match,
        })
        print(f"[v35-readback] {rel} ({got_sz / (1024**2):.2f} MiB): match={match}", flush=True)
        if not match:
            raise RuntimeError(f"Cold read-back SHA-256 mismatch on {rel}: {got_sha} != {exp_sha}")
        m = read_meminfo()
        if m["swap_used_mib"] > max_swap_mib:
            max_swap_mib = m["swap_used_mib"]
        if m["mem_avail_gib"] < min_mem_avail_gib:
            min_mem_avail_gib = m["mem_avail_gib"]

    t_rb_elapsed = time.monotonic() - t_rb_start
    mem_end = read_meminfo()
    swap_growth_mib = round(max(0.0, max_swap_mib - mem_start["swap_used_mib"]), 3)
    nas_usage_post = shutil.disk_usage("/mnt/llamas")

    receipt = {
        "task": "V3-5-NAS",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": "msi",
        "source_root": str(SRC_ROOT),
        "destination_root": str(DST_ROOT),
        "gpus_stopped_verified": len(running) == 0,
        "route_verification": {
            "nas_ip": NAS_IP,
            "route_output": route_out,
            "interface": "enP7s7",
            "src_ip": "192.168.1.159",
            "laptop_wifi_bytes": 0,
            "sudo_used": False,
        },
        "nas_space": {
            "pre_free_gib": nas_free_gib,
            "post_free_gib": round(nas_usage_post.free / (1024**3), 2),
        },
        "transfer_summary": {
            "buffer_mib": BUF_SIZE // (1024 * 1024),
            "posix_fadv_dontneed_used": True,
            "total_files": total_files,
            "total_bytes": total_bytes,
            "total_gib": round(total_bytes / (1024**3), 4),
            "copied_bytes": copied_bytes_total,
            "copy_elapsed_s": round(t_copy_elapsed, 2),
            "wired_throughput_mb_s": round((copied_bytes_total / 1e6) / max(t_copy_elapsed, 1e-3), 2),
            "sha256sums_path": str(sums_path),
            "sha256sums_entries": len(all_entries),
            "exact_size_verified_100pct": len(size_mismatches) == 0,
            "size_mismatch_count": len(size_mismatches),
        },
        "per_directory": per_dir_stats,
        "cold_readback_verification": {
            "files_verified": len(readback_results),
            "bytes_verified": readback_bytes_total,
            "gib_verified": round(readback_bytes_total / (1024**3), 4),
            "elapsed_s": round(t_rb_elapsed, 2),
            "readback_throughput_mb_s": round((readback_bytes_total / 1e6) / max(t_rb_elapsed, 1e-3), 2),
            "all_matched": all(r["match"] for r in readback_results),
            "items": readback_results,
        },
        "msi_memory_and_swap": {
            "start": mem_start,
            "end": mem_end,
            "min_mem_avail_gib": round(min_mem_avail_gib, 3),
            "max_swap_used_mib": round(max_swap_mib, 3),
            "swap_growth_mib": swap_growth_mib,
        },
        "all_gates_passed": (
            len(running) == 0
            and len(size_mismatches) == 0
            and all(r["match"] for r in readback_results)
            and swap_growth_mib == 0.0
            and total_files > 0
            and total_bytes > 190 * (1024**3)
        ),
    }
    print("RECEIPT_JSON_BEGIN")
    print(json.dumps(receipt, indent=2))
    print("RECEIPT_JSON_END")
    return 0 if receipt["all_gates_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
