#!/usr/bin/env python3
"""TensorFold-Surgical V1.52 — Stage-C C1-A Hybrid Pack Splicer (Fast Cached-FD + Vectorized Edition).
Copyright 2026 Jeff (@jeff-defuser) and Contributors. Licensed under Apache-2.0.

Assembles 46 O_DIRECT 4,096 B aligned shards for DeepSeek-V4.1-Flash-1214 Stage-C C1-A:
  - Cached per-shard source FDs (eliminates ~50,000 open/close syscalls).
  - Vectorized NumPy 4D->3D trellis rejoin (zero Python row loops).
  - Bounded multi-shard parallelism (`--workers`, default 4) with strict POSIX_FADV_DONTNEED
    page-cache hygiene so SwapUsed delta == 0.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import pathlib
import shutil
import struct
import time
from typing import Any, Callable

import numpy as np

ALIGN_BYTES = 4096
STREAM_CHUNK = 8 * 1024 * 1024
FLUSH_INTERVAL = 256 * 1024 * 1024
DTYPE_ITEMSIZE = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2, "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}
TensorWriter = Callable[[int, Any, dict[pathlib.Path, int]], int]
TensorSpec = tuple[str, str, list[int], int, TensorWriter]


def align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


def drop_page_cache(fd: int, offset: int = 0, length: int = 0) -> None:
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def read_safetensors_header(path: pathlib.Path) -> tuple[int, dict[str, Any]]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        return 8 + hdr_len, json.loads(f.read(hdr_len).decode("utf-8"))


def write_all_fd(fd: int, data: bytes | memoryview, hasher: Any) -> int:
    mv = memoryview(data)
    written = 0
    while written < len(mv):
        n = os.write(fd, mv[written:])
        if n <= 0:
            raise OSError("short write")
        written += n
    hasher.update(mv)
    return written


def _get_fd(fd_cache: dict[pathlib.Path, int], path: pathlib.Path) -> int:
    fd = fd_cache.get(path)
    if fd is None:
        fd = os.open(str(path), os.O_RDONLY)
        fd_cache[path] = fd
    return fd


def make_file_copy_writer(src_path: pathlib.Path, src_offset: int, nbytes: int) -> TensorWriter:
    def _write(out_fd: int, hasher: Any, fd_cache: dict[pathlib.Path, int]) -> int:
        sfd = _get_fd(fd_cache, src_path)
        rem, off, done = nbytes, src_offset, 0
        while rem > 0:
            chunk = os.pread(sfd, min(STREAM_CHUNK, rem), off)
            if not chunk:
                raise EOFError(f"short pread {src_path} at {off}")
            write_all_fd(out_fd, chunk, hasher)
            off += len(chunk)
            rem -= len(chunk)
            done += len(chunk)
        return done
    return _write


def make_rejoined_trellis_writer(src_path: pathlib.Path, src_offset: int, nbytes: int, shape4d: list[int]) -> TensorWriter:
    """Vectorized 4D rank-block trellis [2, kt, nt_half, words] I16 -> 3D [kt, 2*nt_half, words] I16."""
    s0, kt, nt_half, words = shape4d
    assert s0 == 2 and nbytes == s0 * kt * nt_half * words * 2

    def _write(out_fd: int, hasher: Any, fd_cache: dict[pathlib.Path, int]) -> int:
        sfd = _get_fd(fd_cache, src_path)
        raw = os.pread(sfd, nbytes, src_offset)
        if len(raw) != nbytes:
            buf = bytearray(raw)
            while len(buf) < nbytes:
                c = os.pread(sfd, min(STREAM_CHUNK, nbytes - len(buf)), src_offset + len(buf))
                if not c:
                    raise EOFError(f"short pread trellis {src_path}")
                buf.extend(c)
            raw = bytes(buf)
        arr = np.frombuffer(raw, dtype=np.uint16).reshape(2, kt, nt_half, words)
        out = np.empty((kt, 2, nt_half, words), dtype=np.uint16)
        out[:, 0, :, :] = arr[0]
        out[:, 1, :, :] = arr[1]
        return write_all_fd(out_fd, memoryview(out.reshape(-1)).cast("B"), hasher)
    return _write


def write_aligned_safetensors_streaming(
    out_path: pathlib.Path,
    specs: list[TensorSpec],
    metadata: dict[str, str],
) -> dict[str, Any]:
    header: dict[str, Any] = {"__metadata__": metadata}
    cur, aligned_starts = 0, []
    for name, dt, sh, nbytes, _ in specs:
        assert nbytes == math.prod(sh) * DTYPE_ITEMSIZE[dt], (name, dt, sh, nbytes)
        cur = align_up(cur, ALIGN_BYTES)
        aligned_starts.append(cur)
        header[name] = {"dtype": dt, "shape": sh, "data_offsets": [cur, cur + nbytes]}
        cur += nbytes

    raw_hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    padded_base = align_up(8 + len(raw_hdr), ALIGN_BYTES)
    hdr_bytes = raw_hdr + b" " * (padded_base - 8 - len(raw_hdr))
    assert (8 + len(hdr_bytes)) % ALIGN_BYTES == 0

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    hasher = hashlib.sha256()
    fd_cache: dict[pathlib.Path, int] = {}
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        write_all_fd(fd, struct.pack("<Q", len(hdr_bytes)) + hdr_bytes, hasher)
        data_pos = since_flush = 0
        zeros = b"\x00" * ALIGN_BYTES
        for (name, dt, sh, nbytes, writer), target_start in zip(specs, aligned_starts):
            pad = target_start - data_pos
            if pad > 0:
                write_all_fd(fd, zeros[:pad], hasher)
                data_pos += pad
            wrote = writer(fd, hasher, fd_cache)
            assert wrote == nbytes, (name, wrote, nbytes)
            data_pos += wrote
            since_flush += wrote + pad
            if since_flush >= FLUSH_INTERVAL:
                os.fsync(fd)
                drop_page_cache(fd, 0, padded_base + data_pos)
                since_flush = 0
        os.fsync(fd)
        total_size = padded_base + data_pos
        drop_page_cache(fd, 0, total_size)
    finally:
        os.close(fd)
        for sfd in fd_cache.values():
            drop_page_cache(sfd, 0, 0)
            os.close(sfd)

    os.replace(tmp_path, out_path)
    return {
        "file": out_path.name,
        "num_tensors": len(specs),
        "file_size_bytes": total_size,
        "sha256": hasher.hexdigest(),
        "tensor_names": [s[0] for s in specs],
    }


def build_c1a_plan(avifenesh_plan_path: pathlib.Path) -> tuple[dict[str, list[int]], dict[str, Any]]:
    plan = json.loads(avifenesh_plan_path.read_text())
    tier_map: dict[str, list[int]] = {}
    stats: dict[str, Any] = {"total_hot": 0, "total_mul1": 0, "hot_per_layer": [], "mul1_pairs": {}}
    for l in range(40):
        ld = plan["layers"][str(l)]
        ks, kd = ld["k"], ld.get("k_down", ld["k"])
        assert len(ks) == 384 and len(kd) == 384
        hot = [e for e in range(384) if (int(ks[e]), int(kd[e])) in ((4, 4), (4, 5), (5, 5))]
        if not hot:
            hot = [max(range(384), key=lambda e: (int(ks[e]) + int(kd[e]), int(kd[e])))]
        hot_set = set(hot)
        row = []
        for e in range(384):
            if e in hot_set:
                row.append(0)
                stats["total_hot"] += 1
            else:
                row.append(1)
                stats["total_mul1"] += 1
                pair = f"{ks[e]}/{kd[e]}"
                stats["mul1_pairs"][pair] = stats["mul1_pairs"].get(pair, 0) + 1
        tier_map[str(l)] = row
        stats["hot_per_layer"].append(len(hot))
    return tier_map, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-1214", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-raw/deepseek_1214"))
    ap.add_argument("--raw-avifenesh", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-raw/avifenesh_exl3_28bpw"))
    ap.add_argument("--ref-surgical", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-tf-surgical"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-tf-stagec"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t_all = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tier_map, plan_stats = build_c1a_plan(args.raw_avifenesh / "exl3_moe_plan.json")
    engram_src = {
        li: (sp := args.raw_1214 / f"model-{si:05d}-of-00048.safetensors", *read_safetensors_header(sp))
        for li, si in ((1, 47), (14, 48))
    }

    weight_map: dict[str, str] = {}
    shard_records: list[dict[str, Any]] = []

    for shard_idx in (1, 2, 43, 44, 45, 46):
        t0 = time.monotonic()
        out_name = f"model-{shard_idx:05d}-of-00046.safetensors"
        out_path, ref_path = args.out_dir / out_name, args.ref_surgical / out_name
        if ref_path.is_file():
            out_path.unlink(missing_ok=True)
            os.link(ref_path, out_path)
            _, hdr = read_safetensors_header(out_path)
            tnames = sorted(k for k in hdr if k != "__metadata__")
            for tn in tnames:
                weight_map[tn] = out_name
            shard_records.append({"file": out_name, "num_tensors": len(tnames), "file_size_bytes": out_path.stat().st_size, "kind": "hardlinked_lossless_1214_static", "elapsed_s": round(time.monotonic() - t0, 3)})
        else:
            src_path = args.raw_1214 / f"model-{shard_idx:05d}-of-00048.safetensors"
            base, hdr = read_safetensors_header(src_path)
            specs = [(n, hdr[n]["dtype"], list(hdr[n]["shape"]), hdr[n]["data_offsets"][1] - hdr[n]["data_offsets"][0],
                      make_file_copy_writer(src_path, base + hdr[n]["data_offsets"][0], hdr[n]["data_offsets"][1] - hdr[n]["data_offsets"][0]))
                     for n in sorted(k for k in hdr if k != "__metadata__")]
            rec = write_aligned_safetensors_streaming(out_path, specs, {"format": "pt", "stage": "stage-c-c1a"})
            for tn in rec.pop("tensor_names"):
                weight_map[tn] = out_name
            rec.update(kind="lossless_1214_static", elapsed_s=round(time.monotonic() - t0, 2))
            shard_records.append(rec)

    def build_layer(layer_idx: int) -> tuple[str, dict[str, Any], list[str]]:
        t0 = time.monotonic()
        shard_idx = layer_idx + 3
        out_name = f"model-{shard_idx:05d}-of-00046.safetensors"
        src_1214 = args.raw_1214 / f"model-{shard_idx:05d}-of-00048.safetensors"
        src_avi = args.raw_avifenesh / f"model-exl3-L{layer_idx:02d}.safetensors"
        b1214, h1214 = read_safetensors_header(src_1214)
        bavi, havi = read_safetensors_header(src_avi)
        tiers = tier_map[str(layer_idx)]
        specs: list[TensorSpec] = []
        for n in sorted(k for k in h1214 if k != "__metadata__" and ".ffn.experts." not in k):
            s, e = h1214[n]["data_offsets"]
            specs.append((n, h1214[n]["dtype"], list(h1214[n]["shape"]), e - s, make_file_copy_writer(src_1214, b1214 + s, e - s)))
        if layer_idx in engram_src:
            esp, eb, eh = engram_src[layer_idx]
            for n in sorted(k for k in eh if k != "__metadata__" and not k.endswith((".engram.embed.weight", ".engram.embed.scale"))):
                s, e = eh[n]["data_offsets"]
                specs.append((n, eh[n]["dtype"], list(eh[n]["shape"]), e - s, make_file_copy_writer(esp, eb + s, e - s)))
        n_hot = n_mul1 = 0
        for eid in range(384):
            pref = f"layers.{layer_idx}.ffn.experts.{eid}"
            if tiers[eid] == 0:
                n_hot += 1
                for p in ("w1", "w2", "w3"):
                    for suf in ("weight", "scale"):
                        tn = f"{pref}.{p}.{suf}"
                        s, e = h1214[tn]["data_offsets"]
                        specs.append((tn, h1214[tn]["dtype"], list(h1214[tn]["shape"]), e - s, make_file_copy_writer(src_1214, b1214 + s, e - s)))
            else:
                n_mul1 += 1
                for p in ("w1", "w2", "w3"):
                    for fld in ("trellis", "suh", "svh", "mul1"):
                        tn = f"{pref}.{p}.{fld}"
                        m = havi[tn]
                        s, e = m["data_offsets"]
                        sh = list(m["shape"])
                        if fld == "trellis" and len(sh) == 4:
                            specs.append((tn, m["dtype"], [sh[1], sh[0] * sh[2], sh[3]], e - s, make_rejoined_trellis_writer(src_avi, bavi + s, e - s, sh)))
                        else:
                            specs.append((tn, m["dtype"], sh, e - s, make_file_copy_writer(src_avi, bavi + s, e - s)))
        rec = write_aligned_safetensors_streaming(
            args.out_dir / out_name, specs,
            {"format": "pt", "tensorfold_surgical_version": "v3.4-stagec-c1a", "odirect_align": str(ALIGN_BYTES)},
        )
        tnames = rec.pop("tensor_names")
        rec.update(kind="stage_c_hybrid_layer", layer=layer_idx, hot=n_hot, mul1=n_mul1, elapsed_s=round(time.monotonic() - t0, 2))
        return out_name, rec, tnames

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for out_name, rec, tnames in pool.map(build_layer, range(40)):
            for tn in tnames:
                weight_map[tn] = out_name
            shard_records.append(rec)

    for item in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "LICENSE"):
        if (src := args.ref_surgical / item).is_file():
            shutil.copy2(src, args.out_dir / item)
    if (enc := args.ref_surgical / "encoding").is_dir():
        shutil.copytree(enc, args.out_dir / "encoding", dirs_exist_ok=True)

    total_bytes = sum(r["file_size_bytes"] for r in shard_records)
    (args.out_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2) + "\n")
    (args.out_dir / "surgical_tiers.json").write_text(json.dumps({"plan": "stage-c-c1a", "stats": plan_stats, "expert_tier_map": tier_map}, indent=2) + "\n")
    receipt = {"stage": "V3-4-Stage-C-C1A", "total_shards": len(shard_records), "total_tensors": len(weight_map), "total_bytes": total_bytes, "total_gib": round(total_bytes / 1024**3, 3), "elapsed_s": round(time.monotonic() - t_all, 1), "plan_stats": plan_stats, "shards": shard_records}
    (args.out_dir / "stage_c_splice_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[stage-c] COMPLETE: {len(weight_map)} tensors, {receipt['total_gib']} GiB in {receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
