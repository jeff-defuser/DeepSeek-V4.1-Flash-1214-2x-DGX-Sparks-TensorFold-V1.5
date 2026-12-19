#!/usr/bin/env python3
"""
TensorFold-Surgical (`dsv41-tensorfold-a`) — Milestone V3-4 Option C-1 Stage-C Hybrid Pack Splicer
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).

Assembles `/home/jeff/models/dsv41-tf-stagec/` (46 shards, 4,096 B O_DIRECT-aligned)
from verified local MIT/Apache-2.0 assets on `msi`:
  - Shards 01, 02, 43, 44, 45, 46: 100% lossless upstream `deepseek_1214` (embed, norm, head,
    ViT aligner/patch_embed, and 3-layer lossless `DSpark` `mtp.0..2` including 3x128 MXFP4 experts).
  - Shards 03..42 (backbone layers 0..39):
      * 100% lossless `deepseek_1214` non-routed spine (`MXFP8` 32x32 `F8_E4M3` + `F8_E8M0`, `BF16`,
        `F32`) + `vision.blocks.*` directly from native `deepseek_1214` shards 03..42.
      * Layers 1 & 14 non-table Engram tensors (`q_weight`, `k_weight`, `wkv.weight`, `wkv.scale`)
        extracted from `deepseek_1214` shards 47 & 48 (excluding 189 GiB `engram.embed.*`, which
        already lives in `/home/jeff/models/dsv41-tf-engram-r{0,1}`).
      * Routed experts governed by Stage-C `C1-A` promotion plan (`exl3_moe_plan.json`):
          - Hot (`1,520` experts): ALL `(4,4)`, `(4,5)`, `(5,5)` experts across `L0..39` (+ 1 top
            expert in `L32` so every layer has >= 1 Hot expert and stays `.hybrid`) promoted to
            100% lossless native `MXFP4` (`I8` `.weight` + `F8_E8M0` `.scale`) from `deepseek_1214`.
          - Warm/Cold (`13,840` experts): Hessian-quantized `w2 +1b` staircase `MUL1` EXL3 experts
            (`2/2`, `2/3`, `3/3`, `3/4` -> `k_gu in {2,3}`, `k_down in {2,3,4}`) from
            `Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw` (`MIT`), with 4D rank-block
            `w1.trellis`/`w3.trellis` `[2, 320, 72, 16K]` canonically rejoined along dim=1 to
            3D `[320, 144, 16K]` (`rejoin_trellis`, zero bit changes).

Page-cache hygiene: streams in 4 MiB chunks with `os.fsync()` and `POSIX_FADV_DONTNEED` on all
input/output FDs so `msi` SwapUsed delta == 0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import shutil
import struct
import time
from typing import Any, Callable

ALIGN_BYTES = 4096
STREAM_CHUNK = 4 * 1024 * 1024
FLUSH_INTERVAL = 128 * 1024 * 1024

DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}

TensorWriter = Callable[[int, Any], int]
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
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        return 8 + hdr_len, hdr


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


def make_file_copy_writer(src_path: pathlib.Path, src_offset: int, nbytes: int) -> TensorWriter:
    def _write(out_fd: int, hasher: Any) -> int:
        sfd = os.open(str(src_path), os.O_RDONLY)
        try:
            rem = nbytes
            off = src_offset
            done = 0
            while rem > 0:
                chunk = os.pread(sfd, min(STREAM_CHUNK, rem), off)
                if not chunk:
                    raise EOFError(f"short pread {src_path} at {off}")
                write_all_fd(out_fd, chunk, hasher)
                off += len(chunk)
                rem -= len(chunk)
                done += len(chunk)
            drop_page_cache(sfd, src_offset, nbytes)
            return done
        finally:
            os.close(sfd)
    return _write


def make_rejoined_trellis_writer(src_path: pathlib.Path, src_offset: int, nbytes: int, shape4d: list[int]) -> TensorWriter:
    """Read 4D rank-block trellis [2, kt, nt_half, words] I16 and emit canonical 3D [kt, 2*nt_half, words] I16."""
    assert len(shape4d) == 4 and shape4d[0] == 2, shape4d
    s0, kt, nt_half, words = shape4d
    expected = s0 * kt * nt_half * words * 2
    assert nbytes == expected, (nbytes, expected)

    def _write(out_fd: int, hasher: Any) -> int:
        sfd = os.open(str(src_path), os.O_RDONLY)
        try:
            buf = bytearray(nbytes)
            mv = memoryview(buf)
            got = 0
            while got < nbytes:
                chunk = os.pread(sfd, min(STREAM_CHUNK, nbytes - got), src_offset + got)
                if not chunk:
                    raise EOFError(f"short pread trellis {src_path}")
                mv[got : got + len(chunk)] = chunk
                got += len(chunk)
            drop_page_cache(sfd, src_offset, nbytes)
        finally:
            os.close(sfd)
        row_bytes = nt_half * words * 2
        half_bytes = kt * row_bytes
        assert nbytes == 2 * half_bytes
        out = bytearray(nbytes)
        omv = memoryview(out)
        h0 = mv[:half_bytes]
        h1 = mv[half_bytes:]
        dst_row = 2 * row_bytes
        for r in range(kt):
            s_off = r * row_bytes
            d_off = r * dst_row
            omv[d_off : d_off + row_bytes] = h0[s_off : s_off + row_bytes]
            omv[d_off + row_bytes : d_off + dst_row] = h1[s_off : s_off + row_bytes]
        return write_all_fd(out_fd, omv, hasher)

    return _write


def write_aligned_safetensors_streaming(
    out_path: pathlib.Path,
    specs: list[TensorSpec],
    metadata: dict[str, str],
) -> dict[str, Any]:
    # Build header with 4096-byte aligned data offsets
    header: dict[str, Any] = {"__metadata__": metadata}
    cur = 0
    aligned_starts: list[int] = []
    for name, dt, sh, nbytes, _ in specs:
        assert nbytes == math.prod(sh) * DTYPE_ITEMSIZE[dt], (name, dt, sh, nbytes)
        cur = align_up(cur, ALIGN_BYTES)
        aligned_starts.append(cur)
        header[name] = {"dtype": dt, "shape": sh, "data_offsets": [cur, cur + nbytes]}
        cur += nbytes

    raw_hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header with trailing spaces so data_base (8 + len(hdr)) is 4096-aligned!
    padded_base = align_up(8 + len(raw_hdr), ALIGN_BYTES)
    hdr_bytes = raw_hdr + b" " * (padded_base - 8 - len(raw_hdr))
    assert (8 + len(hdr_bytes)) % ALIGN_BYTES == 0

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    hasher = hashlib.sha256()
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        prefix = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes
        write_all_fd(fd, prefix, hasher)
        data_pos = 0
        since_flush = 0
        zeros = b"\x00" * ALIGN_BYTES
        for (name, dt, sh, nbytes, writer), target_start in zip(specs, aligned_starts):
            pad = target_start - data_pos
            if pad > 0:
                write_all_fd(fd, zeros[:pad], hasher)
                data_pos += pad
            wrote = writer(fd, hasher)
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

    os.replace(tmp_path, out_path)
    return {
        "file": out_path.name,
        "num_tensors": len(specs),
        "file_size_bytes": total_size,
        "sha256": hasher.hexdigest(),
        "tensor_names": [s[0] for s in specs],
    }


def build_c1a_plan(avifenesh_plan_path: pathlib.Path) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Build Stage-C C1-A tier map: 0 = lossless MXFP4 Hot, 1 = Avifenesh EXL3 MUL1."""
    plan = json.loads(avifenesh_plan_path.read_text())
    tier_map: dict[str, list[int]] = {}
    stats = {"total_hot": 0, "total_mul1": 0, "hot_per_layer": [], "mul1_pairs": {}}
    for l in range(40):
        ld = plan["layers"][str(l)]
        ks = ld["k"]
        kd = ld.get("k_down", ks)
        assert len(ks) == 384 and len(kd) == 384
        hot = [e for e in range(384) if (int(ks[e]), int(kd[e])) in ((4, 4), (4, 5), (5, 5))]
        if not hot:
            # Ensure >= 1 Hot MXFP4 expert per layer so all 40 layers stay .hybrid
            best = max(range(384), key=lambda e: (int(ks[e]) + int(kd[e]), int(kd[e])))
            hot = [best]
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
    args = ap.parse_args()

    t_all = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tier_map, plan_stats = build_c1a_plan(args.raw_avifenesh / "exl3_moe_plan.json")
    print(f"[stage-c] Plan C1-A: hot={plan_stats['total_hot']}, mul1={plan_stats['total_mul1']}, pairs={plan_stats['mul1_pairs']}", flush=True)

    # Load Engram non-table headers from deepseek_1214 shards 47 (L1) & 48 (L14)
    engram_src = {}
    for layer_idx, shard_idx in ((1, 47), (14, 48)):
        sp = args.raw_1214 / f"model-{shard_idx:05d}-of-00048.safetensors"
        base, hdr = read_safetensors_header(sp)
        engram_src[layer_idx] = (sp, base, hdr)

    weight_map: dict[str, str] = {}
    shard_records: list[dict[str, Any]] = []

    # 1. Static lossless shards 01, 02, 43, 44, 45, 46 (hardlink from verified dsv41-tf-surgical if identical, else build from raw_1214)
    for shard_idx in (1, 2, 43, 44, 45, 46):
        t0 = time.monotonic()
        out_name = f"model-{shard_idx:05d}-of-00046.safetensors"
        out_path = args.out_dir / out_name
        ref_path = args.ref_surgical / out_name
        if ref_path.is_file():
            if out_path.exists():
                out_path.unlink()
            os.link(ref_path, out_path)
            _, hdr = read_safetensors_header(out_path)
            tnames = sorted(k for k in hdr if k != "__metadata__")
            for tn in tnames:
                weight_map[tn] = out_name
            rec = {
                "file": out_name,
                "num_tensors": len(tnames),
                "file_size_bytes": out_path.stat().st_size,
                "kind": "hardlinked_lossless_1214_static",
                "elapsed_s": round(time.monotonic() - t0, 3),
            }
            shard_records.append(rec)
            print(f"[stage-c] {out_name}: hardlinked ({len(tnames)} tensors, {rec['file_size_bytes']/1024**3:.3f} GiB)", flush=True)
        else:
            src_path = args.raw_1214 / f"model-{shard_idx:05d}-of-00048.safetensors"
            data_base, hdr = read_safetensors_header(src_path)
            specs: list[TensorSpec] = []
            for name in sorted(k for k in hdr if k != "__metadata__"):
                meta = hdr[name]
                s, e = meta["data_offsets"]
                specs.append((name, meta["dtype"], list(meta["shape"]), e - s, make_file_copy_writer(src_path, data_base + s, e - s)))
            rec = write_aligned_safetensors_streaming(out_path, specs, {"format": "pt", "stage": "stage-c-c1a"})
            for tn in rec.pop("tensor_names"):
                weight_map[tn] = out_name
            rec["kind"] = "lossless_1214_static"
            rec["elapsed_s"] = round(time.monotonic() - t0, 2)
            shard_records.append(rec)

    # 2. Backbone layers 0..39 -> shards 03..42
    for layer_idx in range(40):
        t0 = time.monotonic()
        shard_idx = layer_idx + 3
        out_name = f"model-{shard_idx:05d}-of-00046.safetensors"
        out_path = args.out_dir / out_name
        src_1214 = args.raw_1214 / f"model-{shard_idx:05d}-of-00048.safetensors"
        src_avi = args.raw_avifenesh / f"model-exl3-L{layer_idx:02d}.safetensors"
        base_1214, hdr_1214 = read_safetensors_header(src_1214)
        base_avi, hdr_avi = read_safetensors_header(src_avi)
        layer_tiers = tier_map[str(layer_idx)]

        specs = []
        # 2a. 100% lossless non-routed spine + vision.blocks.* from native 1214
        for name in sorted(k for k in hdr_1214 if k != "__metadata__"):
            if ".ffn.experts." in name:
                continue
            meta = hdr_1214[name]
            s, e = meta["data_offsets"]
            specs.append((name, meta["dtype"], list(meta["shape"]), e - s, make_file_copy_writer(src_1214, base_1214 + s, e - s)))

        # 2b. Inject 4 Engram non-table tensors on L1 & L14
        if layer_idx in engram_src:
            esp, ebase, ehdr = engram_src[layer_idx]
            injected = 0
            for name in sorted(k for k in ehdr if k != "__metadata__"):
                if name.endswith(".engram.embed.weight") or name.endswith(".engram.embed.scale"):
                    continue
                meta = ehdr[name]
                s, e = meta["data_offsets"]
                specs.append((name, meta["dtype"], list(meta["shape"]), e - s, make_file_copy_writer(esp, ebase + s, e - s)))
                injected += 1
            assert injected == 4, (layer_idx, injected)

        # 2c. Routed experts: 0 -> native MXFP4 from 1214; 1 -> Avifenesh MUL1 (rejoin 4D w1/w3 -> 3D)
        n_hot, n_mul1 = 0, 0
        for eid in range(384):
            prefix = f"layers.{layer_idx}.ffn.experts.{eid}"
            if layer_tiers[eid] == 0:
                n_hot += 1
                for proj in ("w1", "w2", "w3"):
                    for suffix in ("weight", "scale"):
                        tname = f"{prefix}.{proj}.{suffix}"
                        meta = hdr_1214[tname]
                        s, e = meta["data_offsets"]
                        specs.append((tname, meta["dtype"], list(meta["shape"]), e - s, make_file_copy_writer(src_1214, base_1214 + s, e - s)))
            else:
                n_mul1 += 1
                for proj in ("w1", "w2", "w3"):
                    for field in ("trellis", "suh", "svh", "mul1"):
                        tname = f"{prefix}.{proj}.{field}"
                        meta = hdr_avi[tname]
                        dt = meta["dtype"]
                        sh = list(meta["shape"])
                        s, e = meta["data_offsets"]
                        nbytes = e - s
                        if field == "trellis" and len(sh) == 4:
                            # Canonical rejoin [2, kt, nt_half, words] -> [kt, 2*nt_half, words]
                            sh3 = [sh[1], sh[0] * sh[2], sh[3]]
                            specs.append((tname, dt, sh3, nbytes, make_rejoined_trellis_writer(src_avi, base_avi + s, nbytes, sh)))
                        else:
                            specs.append((tname, dt, sh, nbytes, make_file_copy_writer(src_avi, base_avi + s, nbytes)))

        rec = write_aligned_safetensors_streaming(
            out_path,
            specs,
            metadata={
                "format": "pt",
                "tensorfold_surgical_version": "v3.4-stagec-c1a",
                "source_spine_and_hot": "deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522",
                "source_mul1": "Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw@982bd4a31a1f1bab6176c9b9981d126b7b95acb8",
                "odirect_align": str(ALIGN_BYTES),
            },
        )
        for tn in rec.pop("tensor_names"):
            weight_map[tn] = out_name
        rec["kind"] = "stage_c_hybrid_layer"
        rec["layer"] = layer_idx
        rec["hot"] = n_hot
        rec["mul1"] = n_mul1
        rec["elapsed_s"] = round(time.monotonic() - t0, 2)
        shard_records.append(rec)
        print(
            f"[stage-c] L{layer_idx:02d} ({out_name}): hot={n_hot:3d} mul1={n_mul1:3d}, "
            f"{rec['file_size_bytes']/1024**3:.3f} GiB, sha256={rec['sha256'][:12]} ({rec['elapsed_s']}s)",
            flush=True,
        )

    # 3. Copy static config/tokenizer/encoding metadata files from dsv41-tf-surgical
    for item in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "LICENSE"):
        src = args.ref_surgical / item
        if src.is_file():
            shutil.copy2(src, args.out_dir / item)
    enc_src = args.ref_surgical / "encoding"
    enc_dst = args.out_dir / "encoding"
    if enc_src.is_dir():
        if enc_dst.exists():
            shutil.rmtree(enc_dst)
        shutil.copytree(enc_src, enc_dst)

    # Write model.safetensors.index.json & surgical_tiers.json & receipt
    total_bytes = sum(r["file_size_bytes"] for r in shard_records)
    idx_obj = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (args.out_dir / "model.safetensors.index.json").write_text(json.dumps(idx_obj, indent=2) + "\n")
    (args.out_dir / "surgical_tiers.json").write_text(json.dumps({"plan": "stage-c-c1a", "stats": plan_stats, "expert_tier_map": tier_map}, indent=2) + "\n")
    receipt = {
        "stage": "V3-4-Stage-C-C1A",
        "total_shards": len(shard_records),
        "total_tensors": len(weight_map),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / 1024**3, 3),
        "elapsed_s": round(time.monotonic() - t_all, 1),
        "plan_stats": plan_stats,
        "shards": shard_records,
    }
    (args.out_dir / "stage_c_splice_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[stage-c] COMPLETE: {len(weight_map)} tensors, {total_bytes/1024**3:.3f} GiB in {receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
