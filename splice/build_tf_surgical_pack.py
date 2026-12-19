#!/usr/bin/env python3
"""
TensorFold-Surgical (`dsv41-tensorfold-a`) — Milestone S0 Zero-Download Hybrid Pack Splicer
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).

Assembles `/home/jeff/models/dsv41-tf-surgical/` (46 shards, 4,096 B O_DIRECT-aligned)
strictly from local verified assets on `msi` (`0 B` network downloads):
  - Shards 01, 02, 43, 44, 45, 46: 100% lossless upstream `deepseek_1214` (embed, norm, head,
    ViT aligner/patch_embed, and 3-layer lossless `DSpark` `mtp.0..2` including 3x128 MXFP4 experts).
  - Shards 03..42 (backbone layers 0..39):
      * 100% lossless `deepseek_1214` non-routed spine (`MXFP8` 32x32 `F8_E4M3` + `F8_E8M0`, `BF16`,
        `F32`) + `vision.blocks.*` from `diffbot_exl3_3bpw`.
      * Layers 1 & 14 non-table Engram tensors (`q_weight`, `k_weight`, `wkv.weight`, `wkv.scale`)
        extracted from `deepseek_1214` shards 47 & 48 (excluding 189 GiB `engram.embed.*`, which
        is packed into `/home/jeff/models/dsv41-tf-engram-r{0,1}` via `tf-dsv41-engram-pack`).
      * Routed experts governed by Stage-B 5-domain Water-Fill `expert_tier_map`:
          - Tier 0 (`1,283` Hot): unsharded `MXFP4` (`I8` `.weight` + `F8_E8M0` `.scale`, exact
            `TensorFold` `projection.zig` storage contract) from `hot_mxfp4_cache`.
          - Tier 1 (`8,424` Warm): unsharded `3.0b MUL1` (`k2=6`, `.trellis` `[..., 48]` `I16`,
            `.suh`/`.svh` `F16`, `.mul1` `I32`) from `diffbot_exl3_3bpw`.
          - Tier 2 (`5,653` Cold): unsharded `2.0b MUL1` (`k2=4`, `.trellis` `[..., 32]` `I16`)
            quantized directly on `msi` GB10 GPU via `viterbi_mul1_2b_sm121.cu` (`libcudart.so`
            ctypes wrapper, zero PyTorch bloat, < 130 MiB GPU memory) preserving `.suh`/`.svh`/`.mul1`.

Page-cache hygiene: streams tensors in 4 MiB chunks with `os.fsync()` and
`os.posix_fadvise(..., POSIX_FADV_DONTNEED)` on all input/output FDs so `msi` SwapUsed delta == 0.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import time
import zipfile
from typing import Any, Callable

ALIGN_BYTES = 4096
STREAM_CHUNK = 4 * 1024 * 1024
FLUSH_INTERVAL = 128 * 1024 * 1024

TIER_MXFP4_HOT = 0
TIER_MUL1_3B_WARM = 1
TIER_MUL1_2B_COLD = 2

DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

_EXPERT_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(.+)$")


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


def parse_npy_raw(data: bytes) -> tuple[tuple[int, ...], str, memoryview]:
    """Parse a C-contiguous NumPy .npy payload without importing numpy."""
    if data[:6] != b"\x93NUMPY":
        raise ValueError("Invalid .npy magic")
    major, minor = data[6], data[7]
    if major == 1:
        hlen = struct.unpack("<H", data[8:10])[0]
        body_off = 10 + hlen
    elif major in (2, 3):
        hlen = struct.unpack("<I", data[8:12])[0]
        body_off = 12 + hlen
    else:
        raise ValueError(f"Unsupported .npy version {major}.{minor}")
    hdr_str = data[body_off - hlen : body_off].decode("latin1")
    m_descr = re.search(r"'descr'\s*:\s*'([^']+)'", hdr_str)
    m_order = re.search(r"'fortran_order'\s*:\s*(True|False)", hdr_str)
    m_shape = re.search(r"'shape'\s*:\s*\(([^)]*)\)", hdr_str)
    if not (m_descr and m_order and m_shape):
        raise ValueError(f"Failed to parse .npy header: {hdr_str!r}")
    if m_order.group(1) != "False":
        raise ValueError("Fortran-order .npy not supported")
    dims = tuple(int(x.strip()) for x in m_shape.group(1).split(",") if x.strip())
    return dims, m_descr.group(1), memoryview(data)[body_off:]


class CudartViterbi2bQuantizer:
    """Zero-PyTorch ctypes libcudart.so driver for viterbi_mul1_2b_sm121.cu (<130 MiB GPU UMA)."""

    CUDA_MEMCPY_H2D = 1
    CUDA_MEMCPY_D2H = 2

    def __init__(
        self,
        cu_path: pathlib.Path,
        so_path: pathlib.Path,
        *,
        state_bits: int = 10,
        warmup_steps: int = 8,
        num_blocks: int = 288,
        max_chunk_tiles: int = 262_144,
    ) -> None:
        self.state_bits = int(state_bits)
        self.warmup_steps = int(warmup_steps)
        self.num_blocks = int(num_blocks)
        self.max_chunk_tiles = int(max_chunk_tiles)

        if not so_path.exists() or cu_path.stat().st_mtime > so_path.stat().st_mtime:
            so_path.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                "nvcc",
                "-O3",
                "--use_fast_math",
                "--std=c++17",
                "-gencode=arch=compute_121a,code=sm_121a",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                "-I",
                str(cu_path.parent),
                str(cu_path),
                "-o",
                str(so_path),
            ]
            subprocess.run(cmd, check=True)

        self.cudart = self._load_cudart()
        self.cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.cudart.cudaMalloc.restype = ctypes.c_int
        self.cudart.cudaFree.argtypes = [ctypes.c_void_p]
        self.cudart.cudaFree.restype = ctypes.c_int
        self.cudart.cudaMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        self.cudart.cudaMemcpy.restype = ctypes.c_int
        self.cudart.cudaDeviceSynchronize.argtypes = []
        self.cudart.cudaDeviceSynchronize.restype = ctypes.c_int

        self.lib = ctypes.CDLL(str(so_path))
        self.lib.surgical_viterbi_mul1_2b_quantize.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        self.lib.surgical_viterbi_mul1_2b_quantize.restype = ctypes.c_int

        bp_bytes = {
            14: self.num_blocks * 256 * 4096,
            10: self.num_blocks * 256 * 256,
            8: 16,
        }[self.state_bits]
        self.d_bp = self._malloc(bp_bytes)
        self.d_src = self._malloc(self.max_chunk_tiles * 48 * 2)
        self.d_dst = self._malloc(self.max_chunk_tiles * 32 * 2)

    @staticmethod
    def _load_cudart() -> ctypes.CDLL:
        for name in (
            "libcudart.so",
            "/usr/local/cuda/lib64/libcudart.so",
            "/usr/local/cuda/targets/sbsa-linux/lib/libcudart.so",
            "libcudart.so.13",
        ):
            try:
                return ctypes.CDLL(name)
            except OSError:
                continue
        raise RuntimeError("Could not load libcudart.so")

    def _malloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        rc = self.cudart.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes))
        if rc != 0:
            raise RuntimeError(f"cudaMalloc({nbytes}) failed with rc={rc}")
        return ptr

    def close(self) -> None:
        for attr in ("d_src", "d_dst", "d_bp"):
            ptr = getattr(self, attr, None)
            if ptr and ptr.value:
                self.cudart.cudaFree(ptr)
                setattr(self, attr, ctypes.c_void_p(0))

    def quantize_3b_bytes_to_2b(self, raw_3b: bytes, num_tiles: int) -> bytes:
        expected_in = num_tiles * 48 * 2
        if len(raw_3b) != expected_in:
            raise ValueError(f"Expected {expected_in}B for {num_tiles} 3b tiles, got {len(raw_3b)}B")
        out_buf = (ctypes.c_char * (num_tiles * 32 * 2))()
        in_buf = ctypes.create_string_buffer(raw_3b, expected_in)

        in_base = ctypes.addressof(in_buf)
        out_base = ctypes.addressof(out_buf)
        for t0 in range(0, num_tiles, self.max_chunk_tiles):
            n = min(self.max_chunk_tiles, num_tiles - t0)
            in_bytes = n * 48 * 2
            out_bytes = n * 32 * 2
            rc = self.cudart.cudaMemcpy(
                self.d_src,
                ctypes.c_void_p(in_base + t0 * 48 * 2),
                ctypes.c_size_t(in_bytes),
                self.CUDA_MEMCPY_H2D,
            )
            if rc != 0:
                raise RuntimeError(f"cudaMemcpy H2D failed rc={rc}")
            rc = self.lib.surgical_viterbi_mul1_2b_quantize(
                self.d_src,
                self.d_dst,
                self.d_bp,
                ctypes.c_int64(n),
                ctypes.c_int32(self.state_bits),
                ctypes.c_int32(self.warmup_steps),
                ctypes.c_int32(self.num_blocks),
                ctypes.c_void_p(0),
            )
            if rc != 0:
                raise RuntimeError(f"surgical_viterbi_mul1_2b_quantize failed rc={rc}")
            rc = self.cudart.cudaDeviceSynchronize()
            if rc != 0:
                raise RuntimeError(f"cudaDeviceSynchronize failed rc={rc}")
            rc = self.cudart.cudaMemcpy(
                ctypes.c_void_p(out_base + t0 * 32 * 2),
                self.d_dst,
                ctypes.c_size_t(out_bytes),
                self.CUDA_MEMCPY_D2H,
            )
            if rc != 0:
                raise RuntimeError(f"cudaMemcpy D2H failed rc={rc}")
        return bytes(out_buf)


# Entry: (name, dtype, shape, nbytes, writer_fn)
# where writer_fn(emit: Callable[[bytes | memoryview], None]) writes exactly `nbytes`.
TensorSpec = tuple[str, str, list[int], int, Callable[[Callable[[bytes | memoryview], None]], None]]


def make_file_copy_writer(path: pathlib.Path, abs_offset: int, nbytes: int) -> Callable[[Callable[[bytes | memoryview], None]], None]:
    def _write(emit: Callable[[bytes | memoryview], None]) -> None:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            rem = nbytes
            pos = abs_offset
            while rem > 0:
                take = min(STREAM_CHUNK, rem)
                chunk = os.pread(fd, take, pos)
                if len(chunk) != take:
                    raise EOFError(f"Short pread on {path} at {pos}: got {len(chunk)} != {take}")
                emit(chunk)
                drop_page_cache(fd, pos, take)
                pos += take
                rem -= take
        finally:
            os.close(fd)

    return _write


def make_bytes_writer(buf: bytes | memoryview) -> Callable[[Callable[[bytes | memoryview], None]], None]:
    def _write(emit: Callable[[bytes | memoryview], None]) -> None:
        emit(buf)

    return _write


def make_npz_tensor_writer(
    zf: zipfile.ZipFile,
    npz_key: str,
    exp_sh: list[int],
) -> Callable[[Callable[[bytes | memoryview], None]], None]:
    def _write(emit: Callable[[bytes | memoryview], None]) -> None:
        raw_npy = zf.read(npz_key)
        dims, descr, payload = parse_npy_raw(raw_npy)
        if list(dims) != exp_sh or descr != "|u1":
            raise ValueError(f"Unexpected hot npz tensor {npz_key}: dims={dims}, descr={descr}")
        emit(payload)

    return _write


def make_viterbi_2b_writer(
    src_fd: int,
    abs_offset: int,
    src_nbytes: int,
    num_tiles: int,
    quantizer: CudartViterbi2bQuantizer,
    capture_dict: dict[tuple[int, str], bytes] | None = None,
    capture_key: tuple[int, str] | None = None,
) -> Callable[[Callable[[bytes | memoryview], None]], None]:
    def _write(emit: Callable[[bytes | memoryview], None]) -> None:
        raw_3b = os.pread(src_fd, src_nbytes, abs_offset)
        if len(raw_3b) != src_nbytes:
            raise EOFError(f"Short pread for Viterbi at {abs_offset}: got {len(raw_3b)} != {src_nbytes}")
        drop_page_cache(src_fd, abs_offset, src_nbytes)
        raw_2b = quantizer.quantize_3b_bytes_to_2b(raw_3b, num_tiles)
        if capture_dict is not None and capture_key is not None:
            capture_dict[capture_key] = raw_2b
        emit(raw_2b)

    return _write


def write_aligned_safetensors_streaming(
    out_path: pathlib.Path,
    specs: list[TensorSpec],
    metadata: dict[str, str],
) -> dict[str, Any]:
    """Write a 4,096 B-aligned safetensors file streamingly with inline SHA-256 and cache drop."""
    header_obj: dict[str, Any] = {"__metadata__": metadata}
    cur_off = 0
    for name, dtype, shape, nbytes, _ in specs:
        expected = math.prod(shape) * DTYPE_ITEMSIZE[dtype] if shape else DTYPE_ITEMSIZE[dtype]
        if nbytes != expected:
            raise ValueError(f"Byte length mismatch for {name}: {nbytes} != {expected} ({dtype}{shape})")
        cur_off = align_up(cur_off, ALIGN_BYTES)
        header_obj[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [cur_off, cur_off + nbytes],
        }
        cur_off += nbytes
    total_data_bytes = align_up(cur_off, ALIGN_BYTES)

    hdr_raw = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    total_prefix = align_up(8 + len(hdr_raw), ALIGN_BYTES)
    hdr_pad = total_prefix - (8 + len(hdr_raw))
    hdr_padded = hdr_raw + (b" " * hdr_pad)
    assert (8 + len(hdr_padded)) % ALIGN_BYTES == 0

    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    hasher = hashlib.sha256()
    zero_pad = b"\x00" * ALIGN_BYTES
    written_data = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    total_file_written = 0
    last_flushed_pos = 0
    try:
        def _emit_raw(buf: bytes | memoryview) -> None:
            nonlocal total_file_written, last_flushed_pos
            mv = memoryview(buf)
            hasher.update(mv)
            view_off = 0
            while view_off < len(mv):
                n = os.write(fd, mv[view_off:])
                if n <= 0:
                    raise OSError("Short os.write")
                view_off += n
                total_file_written += n
            if total_file_written - last_flushed_pos >= FLUSH_INTERVAL:
                os.fdatasync(fd)
                drop_page_cache(fd, 0, total_file_written)
                last_flushed_pos = total_file_written

        _emit_raw(struct.pack("<Q", len(hdr_padded)))
        _emit_raw(hdr_padded)

        for name, _dtype, _shape, nbytes, writer_fn in specs:
            target_off = header_obj[name]["data_offsets"][0]
            if target_off > written_data:
                pad_len = target_off - written_data
                while pad_len > 0:
                    take = min(ALIGN_BYTES, pad_len)
                    _emit_raw(zero_pad[:take])
                    written_data += take
                    pad_len -= take

            tensor_written = 0

            def _emit_tensor(buf: bytes | memoryview) -> None:
                nonlocal tensor_written, written_data
                _emit_raw(buf)
                tensor_written += len(buf)
                written_data += len(buf)

            writer_fn(_emit_tensor)
            if tensor_written != nbytes:
                raise RuntimeError(f"Writer for {name} emitted {tensor_written}B != {nbytes}B")

        if total_data_bytes > written_data:
            pad_len = total_data_bytes - written_data
            while pad_len > 0:
                take = min(ALIGN_BYTES, pad_len)
                _emit_raw(zero_pad[:take])
                written_data += take
                pad_len -= take

        os.fsync(fd)
        drop_page_cache(fd, 0, 0)
    finally:
        os.close(fd)

    os.replace(tmp_path, out_path)
    file_size = out_path.stat().st_size
    assert file_size == total_prefix + total_data_bytes
    assert file_size % ALIGN_BYTES == 0

    return {
        "file": out_path.name,
        "file_size_bytes": file_size,
        "header_total_bytes": total_prefix,
        "num_tensors": len(specs),
        "aligned_4096": (
            total_prefix % ALIGN_BYTES == 0
            and file_size % ALIGN_BYTES == 0
            and all((total_prefix + header_obj[n]["data_offsets"][0]) % ALIGN_BYTES == 0 for n, *_ in specs)
        ),
        "sha256": hasher.hexdigest(),
        "tensor_names": [s[0] for s in specs],
    }


def verify_layer0_viterbi_parity(
    layer0_cold_eids: list[int],
    layer0_cold_trellises: dict[tuple[int, str], bytes],
    stage_b_rank0: pathlib.Path,
    stage_b_rank1: pathlib.Path,
) -> dict[str, Any]:
    """Verify bit-exact parity between live GPU Viterbi 2.0b and Stage-B rank0+rank1."""
    s0 = stage_b_rank0 / "model-00003-of-00046.safetensors"
    s1 = stage_b_rank1 / "model-00003-of-00046.safetensors"
    if not (s0.is_file() and s1.is_file()):
        return {"verified": False, "reason": "stage-b rank shards not present"}

    b0, h0 = read_safetensors_header(s0)
    b1, h1 = read_safetensors_header(s1)
    checked_experts = 0
    checked_bytes = 0
    mismatches = 0

    with open(s0, "rb") as f0, open(s1, "rb") as f1:
        for proj in ("w1", "w3", "w2"):
            k = f"layers.0.ffn.experts.m2_{proj}.trellis"
            m0 = h0[k]
            m1 = h1[k]
            assert m0["dtype"] == "I16" and m1["dtype"] == "I16"
            assert m0["shape"][0] == len(layer0_cold_eids)
            f0.seek(b0 + m0["data_offsets"][0])
            raw0 = f0.read(m0["data_offsets"][1] - m0["data_offsets"][0])
            f1.seek(b1 + m1["data_offsets"][0])
            raw1 = f1.read(m1["data_offsets"][1] - m1["data_offsets"][0])

            # Check first 8 cold experts across all 3 projections (24 full 46,080-tile matrices)
            sample_count = min(8, len(layer0_cold_eids))
            if proj in ("w1", "w3"):
                # shape per rank: [E, 320, 72, 32] int16 -> concat along axis 2 -> [320, 144, 32]
                row_bytes_half = 72 * 32 * 2
                exp_bytes_half = 320 * row_bytes_half
                for idx in range(sample_count):
                    eid = layer0_cold_eids[idx]
                    got = layer0_cold_trellises[(eid, proj)]
                    p0 = memoryview(raw0)[idx * exp_bytes_half : (idx + 1) * exp_bytes_half]
                    p1 = memoryview(raw1)[idx * exp_bytes_half : (idx + 1) * exp_bytes_half]
                    rebuilt = bytearray(exp_bytes_half * 2)
                    for r in range(320):
                        dst_off = r * row_bytes_half * 2
                        rebuilt[dst_off : dst_off + row_bytes_half] = p0[r * row_bytes_half : (r + 1) * row_bytes_half]
                        rebuilt[dst_off + row_bytes_half : dst_off + 2 * row_bytes_half] = p1[
                            r * row_bytes_half : (r + 1) * row_bytes_half
                        ]
                    if got != bytes(rebuilt):
                        mismatches += 1
                    checked_bytes += len(got)
            else:
                # w2 shape per rank: [E, 72, 320, 32] int16 -> concat along axis 1 -> [144, 320, 32]
                exp_bytes_half = 72 * 320 * 32 * 2
                for idx in range(sample_count):
                    eid = layer0_cold_eids[idx]
                    got = layer0_cold_trellises[(eid, proj)]
                    p0 = raw0[idx * exp_bytes_half : (idx + 1) * exp_bytes_half]
                    p1 = raw1[idx * exp_bytes_half : (idx + 1) * exp_bytes_half]
                    if got != (p0 + p1):
                        mismatches += 1
                    checked_bytes += len(got)
        checked_experts = min(8, len(layer0_cold_eids))
        drop_page_cache(f0.fileno(), 0, 0)
        drop_page_cache(f1.fileno(), 0, 0)

    if mismatches != 0:
        raise AssertionError(f"Layer-0 GPU Viterbi 2.0b parity failed: {mismatches} mismatched matrices!")
    return {
        "verified": True,
        "layer": 0,
        "checked_cold_experts": checked_experts,
        "checked_matrices": checked_experts * 3,
        "checked_bytes": checked_bytes,
        "mismatches": mismatches,
    }


def classify_tp2_resident_bytes(name: str, dtype: str, shape: list[int], nbytes: int) -> tuple[str, int]:
    """Return (category, per_rank_bytes_at_tp2) matching TensorFold names.zig / plan.zig."""
    # Vision & image routing bias ignored by TensorFold text engine (names.zig:ignored)
    if name.startswith(("vision.", "aligner.", "image_")) or name.endswith(".ffn.gate.bias_vl"):
        return "vision_or_ignored", 0

    if name in ("embed.weight", "head.weight"):
        return "embed_norm_head", nbytes // 2
    if name == "norm.weight":
        return "embed_norm_head", nbytes

    if name.startswith("mtp."):
        # DSpark: wq_b, wo_a, wo_b, shared_experts, routed experts split TP=2; rest replicated
        if (
            ".ffn.experts." in name
            or ".ffn.shared_experts." in name
            or ".attn.wq_b." in name
            or ".attn.wo_a." in name
            or ".attn.wo_b." in name
            or name.endswith(".attn.attn_sink")
        ):
            return "dspark", nbytes // 2
        return "dspark", nbytes

    m = _EXPERT_RE.match(name)
    if m:
        _lid, _eid, proj, field = m.groups()
        if field in ("weight", "scale"):
            return "routed_mxfp4_hot", nbytes // 2
        if field == "trellis":
            tier = "routed_mul1_3b_warm" if shape[-1] == 48 else "routed_mul1_2b_cold"
            return tier, nbytes // 2
        if field == "mul1":
            return "routed_meta", 0
        if field in ("suh", "svh"):
            # w1/w3: svh split by 2, suh replicated; w2: suh split by 2, svh replicated
            split = (proj in ("w1", "w3") and field == "svh") or (proj == "w2" and field == "suh")
            return "routed_hadamard_scales", (nbytes // 2 if split else nbytes)

    # Backbone non-routed spine
    if (
        ".ffn.shared_experts." in name
        or ".attn.wq_b." in name
        or ".attn.wo_a." in name
        or ".attn.wo_b." in name
        or name.endswith(".attn.attn_sink")
    ):
        return "backbone_spine", nbytes // 2
    return "backbone_spine", nbytes


def build_pack(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.monotonic()
    raw_1214: pathlib.Path = args.raw_1214
    raw_diffbot: pathlib.Path = args.raw_diffbot
    hot_cache: pathlib.Path = args.hot_cache
    out_dir: pathlib.Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load and cross-verify expert_tier_map against stage_b_waterfill_plan_receipt.json
    stage_b_cfg = json.loads(args.stage_b_config.read_text(encoding="utf-8"))
    tier_map: dict[str, list[int]] = stage_b_cfg["quantization_config"]["expert_tier_map"]
    plan_rec = json.loads(args.plan_receipt.read_text(encoding="utf-8"))

    assert len(tier_map) == 40, f"Expected 40 layers in tier_map, got {len(tier_map)}"
    tot_hot = tot_warm = tot_cold = 0
    for layer_idx in range(40):
        row = tier_map[str(layer_idx)]
        assert len(row) == 384, f"Layer {layer_idx}: expected 384 experts, got {len(row)}"
        c_hot = sum(1 for t in row if t == TIER_MXFP4_HOT)
        c_warm = sum(1 for t in row if t == TIER_MUL1_3B_WARM)
        c_cold = sum(1 for t in row if t == TIER_MUL1_2B_COLD)
        assert c_hot + c_warm + c_cold == 384
        ref_row = plan_rec["per_layer_summary"][layer_idx]
        assert ref_row["layer"] == layer_idx
        assert c_hot == ref_row["nvfp4_hot"], f"L{layer_idx} hot mismatch"
        assert c_warm == ref_row["mul1_3b_warm"], f"L{layer_idx} warm mismatch"
        assert c_cold == ref_row["mul1_2b_cold"], f"L{layer_idx} cold mismatch"
        tot_hot += c_hot
        tot_warm += c_warm
        tot_cold += c_cold
    assert (tot_hot, tot_warm, tot_cold) == (1283, 8424, 5653), (tot_hot, tot_warm, tot_cold)
    print(f"[s0-splice] Verified tier_map: hot={tot_hot}, warm={tot_warm}, cold={tot_cold} (total=15360)", flush=True)

    # Pre-read headers of deepseek_1214 shards 47 & 48 for Engram non-table injection (L1, L14)
    engram_src: dict[int, tuple[pathlib.Path, int, dict[str, Any]]] = {}
    for layer_idx, shard_num in ((1, 47), (14, 48)):
        sp = raw_1214 / f"model-{shard_num:05d}-of-00048.safetensors"
        base, hdr = read_safetensors_header(sp)
        engram_src[layer_idx] = (sp, base, hdr)

    quantizer = CudartViterbi2bQuantizer(
        cu_path=args.viterbi_cu,
        so_path=pathlib.Path("/tmp/libviterbi_mul1_2b_sm121.so"),
        state_bits=args.viterbi_state_bits,
        warmup_steps=args.viterbi_warmup,
        num_blocks=args.viterbi_blocks,
    )

    shard_records: list[dict[str, Any]] = []
    weight_map: dict[str, str] = {}
    tp2_cat_bytes: dict[str, int] = {}
    non_routed_count = 0
    routed_hot_tensors = 0
    routed_warm_tensors = 0
    routed_cold_tensors = 0
    layer0_parity: dict[str, Any] = {}

    try:
        # 1. Static lossless shards 01, 02, 43, 44, 45, 46 from deepseek_1214
        for shard_idx in (1, 2, 43, 44, 45, 46):
            t0 = time.monotonic()
            src_path = raw_1214 / f"model-{shard_idx:05d}-of-00048.safetensors"
            out_name = f"model-{shard_idx:05d}-of-00046.safetensors"
            data_base, hdr = read_safetensors_header(src_path)
            specs: list[TensorSpec] = []
            for name in sorted(k for k in hdr if k != "__metadata__"):
                meta = hdr[name]
                dt = meta["dtype"]
                sh = list(meta["shape"])
                s, e = meta["data_offsets"]
                nbytes = e - s
                specs.append((name, dt, sh, nbytes, make_file_copy_writer(src_path, data_base + s, nbytes)))
                cat, rbytes = classify_tp2_resident_bytes(name, dt, sh, nbytes)
                tp2_cat_bytes[cat] = tp2_cat_bytes.get(cat, 0) + rbytes
                non_routed_count += 1

            rec = write_aligned_safetensors_streaming(
                out_dir / out_name,
                specs,
                metadata={
                    "format": "pt",
                    "tensorfold_surgical_version": "v2.0",
                    "source": "deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522",
                    "odirect_align": str(ALIGN_BYTES),
                },
            )
            for tn in rec["tensor_names"]:
                weight_map[tn] = out_name
            rec["elapsed_s"] = round(time.monotonic() - t0, 2)
            rec["kind"] = "lossless_1214_static"
            del rec["tensor_names"]
            shard_records.append(rec)
            print(
                f"[s0-splice] {out_name}: {rec['num_tensors']} tensors, "
                f"{rec['file_size_bytes']/1024**3:.3f} GiB, sha256={rec['sha256'][:12]} ({rec['elapsed_s']}s)",
                flush=True,
            )

        # 2. Backbone layers 0..39 -> shards 03..42
        for layer_idx in range(40):
            t0 = time.monotonic()
            shard_idx = layer_idx + 3
            src_path = raw_diffbot / f"model-{shard_idx:05d}-of-00048.safetensors"
            out_name = f"model-{shard_idx:05d}-of-00046.safetensors"
            data_base, hdr = read_safetensors_header(src_path)
            layer_tiers = tier_map[str(layer_idx)]

            hot_npz_path = hot_cache / f"layer_{layer_idx:02d}_hot_mxfp4.npz"
            if not hot_npz_path.is_file():
                raise FileNotFoundError(f"Missing hot MXFP4 cache: {hot_npz_path}")

            specs = []
            # 2a. Non-routed spine + vision.blocks.* from diffbot shard
            for name in sorted(k for k in hdr if k != "__metadata__"):
                if ".ffn.experts." in name:
                    continue
                meta = hdr[name]
                dt = meta["dtype"]
                sh = list(meta["shape"])
                s, e = meta["data_offsets"]
                nbytes = e - s
                specs.append((name, dt, sh, nbytes, make_file_copy_writer(src_path, data_base + s, nbytes)))
                cat, rbytes = classify_tp2_resident_bytes(name, dt, sh, nbytes)
                tp2_cat_bytes[cat] = tp2_cat_bytes.get(cat, 0) + rbytes
                non_routed_count += 1

            # 2b. Inject Engram non-table weights on layers 1 & 14 (exclude engram.embed.*)
            if layer_idx in engram_src:
                esp, ebase, ehdr = engram_src[layer_idx]
                injected = 0
                for name in sorted(k for k in ehdr if k != "__metadata__"):
                    if name.endswith(".engram.embed.weight") or name.endswith(".engram.embed.scale"):
                        continue
                    meta = ehdr[name]
                    dt = meta["dtype"]
                    sh = list(meta["shape"])
                    s, e = meta["data_offsets"]
                    nbytes = e - s
                    specs.append((name, dt, sh, nbytes, make_file_copy_writer(esp, ebase + s, nbytes)))
                    cat, rbytes = classify_tp2_resident_bytes(name, dt, sh, nbytes)
                    tp2_cat_bytes[cat] = tp2_cat_bytes.get(cat, 0) + rbytes
                    non_routed_count += 1
                    injected += 1
                assert injected == 4, f"L{layer_idx}: expected 4 injected Engram non-table tensors, got {injected}"

            # 2c. Open hot MXFP4 npz and diffbot raw fd for cold Viterbi quantization
            cold_eids = [e for e, t in enumerate(layer_tiers) if t == TIER_MUL1_2B_COLD]
            layer0_capture_eids = set(cold_eids[:8]) if layer_idx == 0 else set()
            layer0_cold_trellises: dict[tuple[int, str], bytes] = {}

            # Open source shard once for reading cold 3.0b trellises
            src_fd = os.open(str(src_path), os.O_RDONLY)
            zf = zipfile.ZipFile(hot_npz_path, "r")
            try:
                for eid in range(384):
                    tier = layer_tiers[eid]
                    prefix = f"layers.{layer_idx}.ffn.experts.{eid}"

                    if tier == TIER_MXFP4_HOT:
                        for proj, w_sh, s_sh in (
                            ("w1", [2304, 2560], [2304, 160]),
                            ("w2", [5120, 1152], [5120, 72]),
                            ("w3", [2304, 2560], [2304, 160]),
                        ):
                            for suffix, dt, exp_sh in (("weight", "I8", w_sh), ("scale", "F8_E8M0", s_sh)):
                                npz_key = f"e{eid}_{proj}_{suffix}.npy"
                                nbytes = math.prod(exp_sh) * DTYPE_ITEMSIZE[dt]
                                tname = f"{prefix}.{proj}.{suffix}"
                                specs.append((tname, dt, exp_sh, nbytes, make_npz_tensor_writer(zf, npz_key, exp_sh)))
                                cat, rbytes = classify_tp2_resident_bytes(tname, dt, exp_sh, nbytes)
                                tp2_cat_bytes[cat] = tp2_cat_bytes.get(cat, 0) + rbytes
                                routed_hot_tensors += 1

                    elif tier == TIER_MUL1_3B_WARM:
                        for proj in ("w1", "w2", "w3"):
                            for field in ("trellis", "suh", "svh", "mul1"):
                                tname = f"{prefix}.{proj}.{field}"
                                meta = hdr[tname]
                                dt = meta["dtype"]
                                sh = list(meta["shape"])
                                s, e = meta["data_offsets"]
                                nbytes = e - s
                                if field == "trellis":
                                    assert dt == "I16" and sh[-1] == 48, (tname, dt, sh)
                                specs.append((tname, dt, sh, nbytes, make_file_copy_writer(src_path, data_base + s, nbytes)))
                                cat, rbytes = classify_tp2_resident_bytes(tname, dt, sh, nbytes)
                                tp2_cat_bytes[cat] = tp2_cat_bytes.get(cat, 0) + rbytes
                                routed_warm_tensors += 1

                    elif tier == TIER_MUL1_2B_COLD:
                        for proj in ("w1", "w2", "w3"):
                            t_trellis = f"{prefix}.{proj}.trellis"
                            meta = hdr[t_trellis]
                            assert meta["dtype"] == "I16" and meta["shape"][-1] == 48
                            s, e = meta["data_offsets"]
                            num_tiles = meta["shape"][0] * meta["shape"][1]
                            sh_2b = [meta["shape"][0], meta["shape"][1], 32]
                            nbytes_2b = num_tiles * 32 * 2
                            cap_dict = layer0_cold_trellises if eid in layer0_capture_eids else None
                            cap_key = (eid, proj) if eid in layer0_capture_eids else None
                            specs.append((
                                t_trellis,
                                "I16",
                                sh_2b,
                                nbytes_2b,
                                make_viterbi_2b_writer(
                                    src_fd,
                                    data_base + s,
                                    e - s,
                                    num_tiles,
                                    quantizer,
                                    capture_dict=cap_dict,
                                    capture_key=cap_key,
                                ),
                            ))
                            cat, rbytes = classify_tp2_resident_bytes(t_trellis, "I16", sh_2b, nbytes_2b)
                            tp2_cat_bytes[cat] = tp2_cat_bytes.get(cat, 0) + rbytes
                            routed_cold_tensors += 1

                            for field in ("suh", "svh", "mul1"):
                                tname = f"{prefix}.{proj}.{field}"
                                fm = hdr[tname]
                                fdt = fm["dtype"]
                                fsh = list(fm["shape"])
                                fs, fe = fm["data_offsets"]
                                fnbytes = fe - fs
                                specs.append((tname, fdt, fsh, fnbytes, make_file_copy_writer(src_path, data_base + fs, fnbytes)))
                                cat, rbytes = classify_tp2_resident_bytes(tname, fdt, fsh, fnbytes)
                                tp2_cat_bytes[cat] = tp2_cat_bytes.get(cat, 0) + rbytes
                                routed_cold_tensors += 1
                    else:
                        raise ValueError(f"Invalid tier {tier}")

                # Write 4096B-aligned shard while streaming directly to disk
                rec = write_aligned_safetensors_streaming(
                    out_dir / out_name,
                    specs,
                    metadata={
                        "format": "pt",
                        "tensorfold_surgical_version": "v2.0",
                        "layer": str(layer_idx),
                        "tier_counts": f"{sum(t==0 for t in layer_tiers)},{sum(t==1 for t in layer_tiers)},{sum(t==2 for t in layer_tiers)}",
                        "viterbi_state_bits": str(args.viterbi_state_bits),
                        "odirect_align": str(ALIGN_BYTES),
                    },
                )
            finally:
                zf.close()
                drop_page_cache(src_fd, 0, 0)
                os.close(src_fd)
                # Drop page cache on hot npz too
                hfd = os.open(str(hot_npz_path), os.O_RDONLY)
                try:
                    drop_page_cache(hfd, 0, 0)
                finally:
                    os.close(hfd)

            if layer_idx == 0 and args.stage_b_rank0 and args.stage_b_rank1:
                layer0_parity = verify_layer0_viterbi_parity(
                    cold_eids, layer0_cold_trellises, args.stage_b_rank0, args.stage_b_rank1
                )
                print(f"[s0-splice] Layer-0 Viterbi 2.0b parity vs Stage-B Golden: {layer0_parity}", flush=True)

            for tn in rec["tensor_names"]:
                weight_map[tn] = out_name
            rec["elapsed_s"] = round(time.monotonic() - t0, 2)
            rec["kind"] = "backbone_hybrid_layer"
            rec["layer"] = layer_idx
            rec["tier_counts"] = {
                "mxfp4_hot": sum(t == 0 for t in layer_tiers),
                "mul1_3b_warm": sum(t == 1 for t in layer_tiers),
                "mul1_2b_cold": sum(t == 2 for t in layer_tiers),
            }
            del rec["tensor_names"]
            shard_records.append(rec)
            print(
                f"[s0-splice] {out_name} (L{layer_idx:02d} hot={rec['tier_counts']['mxfp4_hot']} "
                f"warm={rec['tier_counts']['mul1_3b_warm']} cold={rec['tier_counts']['mul1_2b_cold']}): "
                f"{rec['file_size_bytes']/1024**3:.3f} GiB, sha256={rec['sha256'][:12]} ({rec['elapsed_s']}s)",
                flush=True,
            )
    finally:
        quantizer.close()

    # 3. Verify exact global tensor counts
    assert non_routed_count == 3921, f"Expected 3921 non-routed tensors, got {non_routed_count}"
    assert routed_hot_tensors == 1283 * 6, f"Expected {1283*6} hot MXFP4 tensors, got {routed_hot_tensors}"
    assert routed_warm_tensors == 8424 * 12, f"Expected {8424*12} warm MUL1 tensors, got {routed_warm_tensors}"
    assert routed_cold_tensors == 5653 * 12, f"Expected {5653*12} cold MUL1 tensors, got {routed_cold_tensors}"
    expected_total_tensors = 3921 + 1283 * 6 + (8424 + 5653) * 12
    assert len(weight_map) == expected_total_tensors, f"{len(weight_map)} != {expected_total_tensors}"

    # 4. Copy tokenizer, encoding, LICENSE, and write checkpoint_metadata.zig-compliant config.json
    for fname in ("LICENSE", "tokenizer.json", "tokenizer_config.json"):
        src = raw_1214 / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
    enc_src = raw_1214 / "encoding"
    if enc_src.exists():
        shutil.copytree(enc_src, out_dir / "encoding", dirs_exist_ok=True)

    cfg = json.loads((raw_1214 / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"] = {
        "quant_method": "exl3",
        "version": "dsq-1 (TensorFold-Surgical-v2)",
        "codebook": "mul1",
        "out_scales": "always",
        "avg_bits": 2.91,
        "surgical_hybrid": True,
        "surgical_tiers_file": "surgical_tiers.json",
        "non_routed_quantization": {
            "quant_method": "deepseek_v4_fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "scale_fmt": "ue8m0",
            "weight_block_size": [32, 32],
            "expert_dtype": "mxfp4_mul1_hybrid",
        },
        "source": "deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522 + Stage-B 5-Domain Water-Fill",
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    total_pack_bytes = sum(r["file_size_bytes"] for r in shard_records)
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_pack_bytes}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )

    resident_tp2_bytes = sum(v for k, v in tp2_cat_bytes.items() if k != "vision_or_ignored")
    manifest = {
        "schema_version": "tensorfold-surgical-s0-splice-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "hf_download_bytes": 0,
        "align_bytes": ALIGN_BYTES,
        "viterbi_state_bits": args.viterbi_state_bits,
        "viterbi_warmup_steps": args.viterbi_warmup,
        "num_shards": len(shard_records),
        "all_shards_4096_aligned": all(r["aligned_4096"] for r in shard_records),
        "total_pack_bytes": total_pack_bytes,
        "total_pack_gib": round(total_pack_bytes / (1024**3), 4),
        "tensor_counts": {
            "non_routed": non_routed_count,
            "routed_mxfp4_hot_tensors": routed_hot_tensors,
            "routed_mul1_3b_warm_tensors": routed_warm_tensors,
            "routed_mul1_2b_cold_tensors": routed_cold_tensors,
            "total_tensors": len(weight_map),
        },
        "expert_tier_counts": {
            "mxfp4_hot": tot_hot,
            "mul1_3b_warm": tot_warm,
            "mul1_2b_cold": tot_cold,
            "total_experts": tot_hot + tot_warm + tot_cold,
        },
        "tp2_resident_bytes_per_rank": {
            "by_category_bytes": tp2_cat_bytes,
            "by_category_gib": {k: round(v / (1024**3), 4) for k, v in tp2_cat_bytes.items()},
            "total_resident_bytes": resident_tp2_bytes,
            "total_resident_gib": round(resident_tp2_bytes / (1024**3), 4),
        },
        "layer0_viterbi_parity": layer0_parity,
        "shards": shard_records,
    }

    tiers_manifest = {
        **manifest,
        "expert_tier_map": tier_map,
    }
    (out_dir / "surgical_tiers.json").write_text(json.dumps(tiers_manifest, indent=2) + "\n", encoding="utf-8")

    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"[s0-splice] COMPLETE in {manifest['elapsed_s']}s: "
        f"{manifest['num_shards']} shards, {manifest['tensor_counts']['total_tensors']} tensors, "
        f"pack={manifest['total_pack_gib']} GiB, TP2 resident={manifest['tp2_resident_bytes_per_rank']['total_resident_gib']} GiB/rank",
        flush=True,
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="TensorFold-Surgical S0 Zero-Download Hybrid Pack Splicer")
    ap.add_argument("--raw-1214", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-raw/deepseek_1214"))
    ap.add_argument("--raw-diffbot", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-raw/diffbot_exl3_3bpw"))
    ap.add_argument("--hot-cache", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-raw/hot_mxfp4_cache"))
    ap.add_argument("--stage-b-config", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-stage-b-rank0/config.json"))
    ap.add_argument("--plan-receipt", type=pathlib.Path, required=True)
    ap.add_argument("--stage-b-rank0", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-stage-b-rank0"))
    ap.add_argument("--stage-b-rank1", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-stage-b-rank1"))
    ap.add_argument("--viterbi-cu", type=pathlib.Path, required=True)
    ap.add_argument("--output-dir", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-tf-surgical"))
    ap.add_argument("--viterbi-state-bits", type=int, default=10, choices=[8, 10, 14])
    ap.add_argument("--viterbi-warmup", type=int, default=8)
    ap.add_argument("--viterbi-blocks", type=int, default=288)
    ap.add_argument("--receipt", type=pathlib.Path, default=None)
    args = ap.parse_args()
    build_pack(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
