"""dsgx10 vision encoder: DeepSeek-V4.1 1017's ViT + aligner as a small side process.

It turns images into the LLM's embedding rows for an image span, using the checkpoint's own
reference code (inference/vision.py, inference/image_processor.py, mounted read-only), so the
preprocessing, the 2D RoPE, the 3x3 aligner and the span layout are the publisher's:

    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]

Every row of the span is returned (bf16, 5120 wide): the delimiters are the learned image_start /
image_newline / image_end vectors, the IMAGE slots the aligner rows in reading order. The engine puts
them in place of the token embeddings at the span's positions (prefill only).

Protocol (TCP, 127.0.0.1 only): request  = u32 len, JSON {"images": [record, ...], "max_rows": N}
                                reply    = u32 len, JSON {"ok", "error", "images": [{rows, hash, ...}]},
                                           u64 len, the rows of every image, bf16, in order.
A record is what encoding.py's image blocks give: {"url": data-URL | http(s) URL} or {"data": b64}.
"max_rows" (optional) lowers --max-rows for one request: the cap on the rows of all its images together.
Over it the reply is {"ok": false, "code": "too_many_rows", "error"} and encoding stops at that image.
With --adaptive-tokens (VISION_ADAPTIVE_TOKENS=1), each image's token cap is lowered to fit max_rows
instead of rejecting when the checkpoint's default vision_max_n_token exceeds its per-image share.
"""

import argparse
import gc
import hashlib
import json
import os
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = 40_000_000  # PIL refuses images over twice this (decompression bombs)

p = argparse.ArgumentParser()
p.add_argument("--model", default="/model")
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, default=18950)
p.add_argument("--max-images", type=int, default=50)
# The rows (image tokens) of all the images of one request together. Memory follows rows, not the number
# of images: each row is 10 KiB here, again in the front-end and again in the engine. dsfront sends its
# own cap (--max-image-rows, the same default) with each request; the lower of the two applies.
p.add_argument("--max-rows", type=int, default=40000)
p.add_argument("--max-bytes", type=int, default=32 << 20)  # per fetched image
p.add_argument("--max-video-bytes", type=int, default=128 << 20)
p.add_argument("--video-timeout-s", type=float, default=60)
p.add_argument("--idle-unload-s", type=float, default=0)   # 0: keep the weights resident
p.add_argument("--embed-cache-mb", type=int, default=int(os.environ.get("VISION_EMBED_CACHE_MB", "256")))
p.add_argument(
    "--adaptive-tokens",
    action="store_true",
    default=os.environ.get("VISION_ADAPTIVE_TOKENS", "0") == "1",
    help="lower per-image vision_max_n_token to fit the request's max_rows cap",
)
a = p.parse_args()

_repo_inf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inference")
_model_inf = os.path.join(a.model, "inference")
# Prefer the recipe's image_processor (carries EXIF orientation handling) while allowing checkpoint-local vision.py.
sys.path.insert(0, _repo_inf)
import image_processor as ip  # noqa: E402
if os.path.isdir(_model_inf) and os.path.abspath(_model_inf) != os.path.abspath(_repo_inf):
    sys.path.insert(0, _model_inf)
import vision as _vision  # noqa: E402
from vision import Aligner, ViT  # noqa: E402
print(f"[vision_encoder] image_processor={ip.__file__} vision={_vision.__file__}", flush=True)

# The reference calls scaled_dot_product_attention on 3D strided views ([heads, n, d] after a
# transpose), which only the MATH backend takes (42 ms per layer at 3.8k patches on GB10). The same
# function on a contiguous 4D view runs the flash kernel (0.65 ms); outputs agree to bf16 rounding.
import torch.nn.functional as _F  # noqa: E402


class _FShim:
    def __getattr__(self, n):
        return getattr(_F, n)

    @staticmethod
    def scaled_dot_product_attention(q, k, v, *a, **kw):
        if q.dim() == 3:
            return _F.scaled_dot_product_attention(q.unsqueeze(0).contiguous(), k.unsqueeze(0).contiguous(),
                                                   v.unsqueeze(0).contiguous(), *a, **kw)[0]
        return _F.scaled_dot_product_attention(q, k, v, *a, **kw)


if os.environ.get("VISION_SDPA_REF", "0") != "1":
    _vision.F = _FShim()

_cfg_path = os.path.join(_model_inf, "config.json")
if not os.path.isfile(_cfg_path):
    _cfg_path = os.path.join(_repo_inf, "config.json")
with open(_cfg_path) as _cf:
    cfg = json.load(_cf)
args = SimpleNamespace(**cfg)
assert args.vision_n_layers > 0

_model = None
_cuda_ready = False
_cuda_error = None
_lock = threading.Lock()
_video_lock = threading.Lock()
_last = time.time()


def _parse_cache_bytes(mb: int) -> int:
    if isinstance(mb, bool) or not isinstance(mb, int) or mb < 0:
        raise ValueError(f"invalid VISION_EMBED_CACHE_MB={mb!r}: must be an integer >= 0")
    return mb << 20


def _compute_cache_namespace(cfg_dict: dict, model_dir: str) -> str:
    """Stable namespace digest covering normalized processor config + checkpoint index."""
    norm_cfg = json.dumps(cfg_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    h = hashlib.sha256()
    h.update(b"tf-vision-embed-v1\0cfg:")
    h.update(norm_cfg)
    h.update(b"\0idx:")
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    try:
        with open(idx_path, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
    except OSError:
        h.update(b"missing")
    return h.hexdigest()


class EmbedCache:
    """Bounded content-addressed host-RAM LRU cache for encoded image span embeddings.

    Entries survive 30 s idle ViT weight unloads and are cleared only on restart,
    explicit clear(), or model/config revision change (via namespace digest in key).
    Active readers pin entries so eviction never drops an in-use embedding.
    """

    def __init__(self, max_bytes: int, namespace: str = "") -> None:
        self.max_bytes = max(0, int(max_bytes))
        self.namespace = namespace
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[int, tuple, bytes, int]] = OrderedDict()
        self._pins: dict[str, int] = {}
        self.resident_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def key(self, raw: bytes, raw_digest: bytes | None = None) -> str:
        d = hashlib.sha256(raw).hexdigest() if raw_digest is None else raw_digest.hex()
        return f"{self.namespace}:{d}"

    def acquire(self, key: str) -> tuple[int, tuple, bytes, int] | None:
        if self.max_bytes <= 0:
            with self._lock:
                self.misses += 1
            return None
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self._pins[key] = self._pins.get(key, 0) + 1
            self.hits += 1
            return entry

    def release(self, key: str) -> None:
        with self._lock:
            n = self._pins.get(key, 0)
            if n <= 1:
                self._pins.pop(key, None)
            else:
                self._pins[key] = n - 1

    def put(self, key: str, rows: int, grid: tuple, blob: bytes, h64: int) -> bool:
        if self.max_bytes <= 0:
            return False
        size = len(blob)
        if size > self.max_bytes:
            return False
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self.resident_bytes -= len(old[2])
            self._evict_locked(size)
            if self.resident_bytes + size > self.max_bytes:
                return False
            self._entries[key] = (rows, tuple(grid), blob, h64)
            self._entries.move_to_end(key)
            self.resident_bytes += size
            return True

    def _evict_locked(self, needed: int) -> None:
        if self.resident_bytes + needed <= self.max_bytes:
            return
        for k in list(self._entries.keys()):
            if self.resident_bytes + needed <= self.max_bytes:
                break
            if self._pins.get(k, 0) > 0:
                continue
            ev = self._entries.pop(k)
            self.resident_bytes -= len(ev[2])
            self.evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._pins.clear()
            self.resident_bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "resident_bytes": self.resident_bytes,
                "max_bytes": self.max_bytes,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
            }


_embed_cache = EmbedCache(_parse_cache_bytes(a.embed_cache_mb), _compute_cache_namespace(cfg, a.model))


def _is_cuda_infra_error(exc: BaseException) -> bool:
    """True for GPU/CUDA context or memory failures (503 vision_unavailable, not 400 bad image)."""
    if isinstance(exc, (MediaError, TooManyRows)):
        return False
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    acc_cls = getattr(torch, "AcceleratorError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    if acc_cls is not None and isinstance(exc, acc_cls):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        if any(k in msg for k in ("cuda error", "out of memory", "cudeviceprimaryctxretain", "cudaerrormemoryallocation")):
            return True
    return False


def _ping_healthy() -> bool:
    if _cuda_error is not None:
        return False
    if os.environ.get("VISION_PRELOAD", "0") == "1" and not _cuda_ready:
        return False
    return True


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def _drop_page_cache(path):
    """Advise the kernel to drop read-once safetensors shard pages from unified-memory page cache."""
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            fadvise(fd, 0, 0, dontneed)
        finally:
            os.close(fd)
    except OSError:
        pass


def load():
    """ViT, aligner and the three delimiter vectors, bf16 on the GPU (the reference's dtypes).

    Streams tensors one-by-one into pre-allocated GPU parameters so CPU RAM never holds a second
    full copy of the ~1 GiB vision weights alongside the GPU copy on unified-memory GB10 hosts,
    and advises the kernel to drop read-once safetensors shard pages afterward.
    """
    global _model, _cuda_ready, _cuda_error
    if _model is not None:
        return _model
    from safetensors import safe_open

    t0 = time.time()
    idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
    want = [k for k in idx if k.startswith(("vision.", "aligner.", "image_"))]
    loaded = 0
    try:
        torch.set_default_dtype(torch.bfloat16)
        torch.set_default_device("cuda")  # as generate.py: the RoPE tables (get_vision_cos_sin) are made on it
        vit, aligner = ViT(args), Aligner(args)
        targets = {f"vision.{k}": v for k, v in vit.state_dict().items()}
        targets.update({f"aligner.{k}": v for k, v in aligner.state_dict().items()})
        delim_keys = ("image_start", "image_newline", "image_end")
        expected = set(targets) | set(delim_keys)
        found = set(want)
        missing = sorted(expected - found)
        unexpected = sorted(found - expected)
        if missing or unexpected:
            raise RuntimeError(f"vision checkpoint keys mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        delim = {}
        for f in sorted({idx[k] for k in want}):
            shard_path = os.path.join(a.model, f)
            with safe_open(shard_path, framework="pt", device="cpu") as h:
                for k in want:
                    if idx[k] != f:
                        continue
                    t = h.get_tensor(k)
                    if k in targets:
                        dst = targets[k]
                        if tuple(t.shape) != tuple(dst.shape):
                            raise RuntimeError(f"vision tensor {k} shape mismatch: {tuple(t.shape)} vs {tuple(dst.shape)}")
                        with torch.no_grad():
                            dst.copy_(t, non_blocking=False)
                    else:
                        delim[k] = t.to("cuda", torch.bfloat16)
                    del t
                    loaded += 1
            _drop_page_cache(shard_path)
        vit.eval(), aligner.eval()
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        if _is_cuda_infra_error(e):
            _cuda_ready = False
            _cuda_error = str(e)[:200]
        raise
    _model = (vit, aligner, delim)
    _cuda_ready = True
    _cuda_error = None
    log(f"loaded {loaded} tensors in {time.time() - t0:.1f} s; cuda allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    return _model


class MediaError(ValueError):
    """A request's image or video cannot be taken; the message is ours and goes to the client as it is."""


def _public(host, kind="image"):
    """Only public addresses are fetched (no loopback, private, link-local or reserved: no SSRF into the
    cluster); VISION_ALLOW_PRIVATE=1 lifts it for tests. `kind` names the input in the message."""
    import ipaddress

    if os.environ.get("VISION_ALLOW_PRIVATE", "0") == "1":
        return
    for fam, _, _, _, sa in socket.getaddrinfo(host, None):
        ip = ipaddress.ip_address(sa[0])
        if not ip.is_global or ip.is_multicast:
            raise MediaError("%s URL host %s is not a public address" % (kind, host))


def fetch(record, max_bytes=None, kind="image"):
    """Image (or, for kind "video", clip) bytes from a record (image_processor.load_image_bytes, with a
    size cap for URLs). The messages name the input by `kind`."""
    limit = a.max_bytes if max_bytes is None else max_bytes
    url = record.get("url")
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        from urllib.parse import urlsplit
        from urllib.request import HTTPRedirectHandler, Request, build_opener

        class Redir(HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, hdrs, newurl):
                _public(urlsplit(newurl).hostname or "", kind)
                return super().redirect_request(req, fp, code, msg, hdrs, newurl)

        _public(urlsplit(url).hostname or "", kind)
        with build_opener(Redir).open(Request(url, headers={"User-Agent": "dsgx10-vision/1"}), timeout=20) as r:
            b = r.read(limit + 1)
        if len(b) > limit:
            raise MediaError("%s larger than %d bytes" % (kind, limit))
        return b
    if isinstance(url, str) and url and not url.startswith("data:"):
        raise MediaError("%s url must be a data: URL or http(s)" % kind)  # no local paths over the API
    src = record.get("source")
    if isinstance(src, dict) and src.get("url") and not src.get("data"):
        return fetch({"url": src["url"]}, limit, kind)
    raw = ip.load_image_bytes(record)
    if len(raw) > limit:
        raise MediaError("%s larger than %d bytes" % (kind, limit))
    return raw


def fetch_video(record):
    """A clip's bytes. Our own refusals (MediaError) go to the client as they are; anything a library
    raises while fetching or unpacking (urllib's "<urlopen error [Errno -2] ...>", base64's "Incorrect
    padding", a socket timeout) is logged and replaced by plain words."""
    from urllib.error import HTTPError

    try:
        return fetch(record, a.max_video_bytes, "video")
    except MediaError:
        raise
    except HTTPError as e:
        raise MediaError("could not fetch the video: the server answered HTTP %d" % e.code) from e
    except Exception as e:  # noqa: BLE001
        log("video fetch failed:", repr(e))
        url = record.get("url") or (record.get("source") or {}).get("url") if isinstance(record, dict) else None
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            raise MediaError("could not fetch the video from its URL") from e
        raise MediaError("the video data is not valid base64") from e


def decode_videos(req):
    videos = req.get("videos")
    budget = req.get("frame_budget", a.max_images)
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise MediaError("invalid video frame budget")
    budget = min(budget, a.max_images)
    if not isinstance(videos, list) or not 1 <= len(videos) <= budget:
        raise MediaError("not enough frame budget for the videos")
    results = []
    with _video_lock:
        for record in videos:
            count = record.get("max_frames", 32)
            if not isinstance(count, int) or isinstance(count, bool) or count < 1:
                raise MediaError("max_frames must be a positive integer")
            # The default of 32 can exceed --max-images. The shared budget already includes that cap.
            count = min(count, budget // len(videos))
            raw = fetch_video(record)
            with tempfile.TemporaryDirectory(prefix="vision-video-") as tmp:
                clip = Path(tmp) / "clip"
                clip.write_bytes(raw)
                try:
                    result = subprocess.run(
                        [sys.executable, str(Path(__file__).with_name("video_frames.py")), str(clip), "--max-frames", str(count)],
                        capture_output=True, timeout=a.video_timeout_s, check=False,
                    )
                except subprocess.TimeoutExpired as e:
                    raise MediaError("video decoding timed out") from e
            # The decoder answers in plain words (video_frames.VideoError). Whatever else comes out of the
            # subprocess (a crash, no JSON, a library's error text on stderr) is logged here and the
            # client is told the clip is not a readable video.
            if result.stderr.strip():
                log("video decoder stderr:", result.stderr[-400:].decode(errors="replace").strip())
            try:
                decoded = json.loads(result.stdout)
            except (ValueError, UnicodeError):
                decoded = None
            if not isinstance(decoded, dict) or result.returncode or not decoded.get("ok"):
                said = decoded.get("error") if isinstance(decoded, dict) else None
                if not isinstance(said, str) or not said or result.returncode not in (0, 1):
                    log("video decoder failed: exit %s, %d B of output" % (result.returncode, len(result.stdout)))
                    said = "not a readable video"
                raise MediaError(said)
            if not isinstance(decoded.get("duration"), (int, float)) or not isinstance(decoded.get("frames"), list):
                raise MediaError("not a readable video")
            results.append({"duration": decoded["duration"], "frames": decoded["frames"]})
            log(f"video {len(raw)} B, {decoded['duration']:.3f} s -> {len(decoded['frames'])} timestamped frames")
    return results


@torch.inference_mode()
def measure(raw: bytes, max_n_token=None):
    """One image read and cut into ViT patches, and the layout of its span (the reference's load_image
    and image_token_types): CPU work. `types.numel()` is the rows the image will take, known here,
    before the ViT has run on it."""
    proc_args = args
    if max_n_token is not None and max_n_token < args.vision_max_n_token:
        proc_args = SimpleNamespace(**{**vars(args), "vision_max_n_token": max_n_token})
    with torch.device("cuda"):  # the same default device as `encode`, as before the two were split
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = ip.load_image({"data": raw}, proc_args)
        types = ip.image_token_types(n_llm_h, n_llm_w)
    return patches, types, (n_vit_h, n_vit_w, n_llm_h, n_llm_w)


@torch.inference_mode()
def encode(patches, types, grid):
    """A measured image's span rows [n, 5120] bf16 and its grid (the reference's encode_image +
    merge_image_embeddings, for one span)."""
    vit, aligner, delim = load()
    with torch.device("cuda"):  # set_default_device is per thread; the RoPE tables are made here
        return _encode(patches, types, grid, vit, aligner, delim)


def _encode(patches, types, grid, vit, aligner, delim):
    n_vit_h, n_vit_w, n_llm_h, n_llm_w = grid
    feats = aligner(vit(patches.to("cuda"), n_vit_h, n_vit_w), n_vit_h, n_vit_w)  # [n_llm_h * n_llm_w, 5120]
    assert feats.shape[0] == n_llm_h * n_llm_w, (feats.shape, n_llm_h, n_llm_w)
    t = types.to("cuda")
    span = torch.empty((t.numel(), feats.shape[1]), dtype=torch.bfloat16, device="cuda")
    span[t == ip.IMAGE_START] = delim["image_start"]
    span[t == ip.IMAGE_END] = delim["image_end"]
    span[t == ip.IMAGE_NEW_LINE] = delim["image_newline"]
    span[t == ip.IMAGE] = feats.to(torch.bfloat16)
    return span, (n_vit_h, n_vit_w, n_llm_h, n_llm_w)


class TooManyRows(ValueError):
    """The images of one request take more rows than the cap (the reply's code: too_many_rows)."""


def row_limit(req):
    """The cap on a request's rows in total: --max-rows, or the request's own max_rows when lower."""
    limit = a.max_rows
    asked = req.get("max_rows")
    if isinstance(asked, int) and not isinstance(asked, bool) and asked > 0:
        limit = min(limit, asked)
    return limit


_MIN_IMAGE_TOKENS = 4  # 1x1 aligner grid: 1 * (1 + 1) + 2


def adaptive_token_cap(limit, count):
    """Per-image token cap under --adaptive-tokens, ensuring at least a 1x1 aligner grid fits."""
    cap = min(args.vision_max_n_token, limit // count)
    if cap < _MIN_IMAGE_TOKENS:
        raise TooManyRows(
            "at most %d image tokens per request; %d images need at least %d (%d per image)"
            % (limit, count, count * _MIN_IMAGE_TOKENS, _MIN_IMAGE_TOKENS)
        )
    return cap


def _image_hash_u64(digest: bytes, grid) -> int:
    """Content hash returned to the engine. Under --adaptive-tokens, bind it to the produced grid so
    same-grid requests still share KV prefix cache while resized grids never collide."""
    if not a.adaptive_tokens:
        return int.from_bytes(digest[:8], "little")
    return int.from_bytes(hashlib.sha256(digest + struct.pack("<4I", *grid)).digest()[:8], "little")


def handle(req):
    recs = req.get("images") or []
    if not recs or len(recs) > a.max_images:
        raise ValueError("between 1 and %d images per request" % a.max_images)
    limit, total = row_limit(req), 0
    adaptive_cap = adaptive_token_cap(limit, len(recs)) if a.adaptive_tokens else None
    cap_tag = f", cap={adaptive_cap}" if adaptive_cap is not None and adaptive_cap < args.vision_max_n_token else ""
    out, blobs = [], []
    touched_cuda = False
    with _lock:
        try:
            for k, r in enumerate(recs, 1):
                t0 = time.time()
                raw = fetch(r)
                raw_digest = hashlib.sha256(raw).digest()
                ckey = _embed_cache.key(raw, raw_digest)
                if adaptive_cap is not None:
                    ckey = f"{ckey}:cap={adaptive_cap}"
                cached = _embed_cache.acquire(ckey)
                if cached is not None:
                    try:
                        c_rows, c_grid, c_blob, c_h64 = cached
                        total += c_rows
                        if total > limit:
                            raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                                              % (limit, k, len(recs), total))
                        blobs.append(c_blob)
                        ms = 1e3 * (time.time() - t0)
                        out.append({"rows": c_rows, "hash": c_h64, "grid": c_grid, "ms": round(ms, 1),
                                    "bytes": len(raw), "cached": True})
                        st = _embed_cache.stats()
                        log(f"image {len(raw)} B -> {c_grid[2]}x{c_grid[3]} tokens ({c_rows} rows{cap_tag}) CACHE HIT in {ms:.1f} ms "
                            f"[hits={st['hits']} misses={st['misses']} evict={st['evictions']} "
                            f"res={st['resident_bytes'] / 2**20:.1f}/{st['max_bytes'] / 2**20:.0f} MiB]")
                        continue
                    finally:
                        _embed_cache.release(ckey)
                if adaptive_cap is not None:
                    patches, types, grid = measure(raw, max_n_token=adaptive_cap)
                else:
                    patches, types, grid = measure(raw)
                total += types.numel()
                if total > limit:  # stop here, before the ViT runs on this image: it and the rest are never encoded
                    raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                                      % (limit, k, len(recs), total))
                touched_cuda = True
                span, g = encode(patches, types, grid)
                assert span.shape[0] == types.numel(), (span.shape, types.numel())
                torch.cuda.synchronize()
                ms = 1e3 * (time.time() - t0)
                blob = span.view(torch.int16).cpu().numpy().tobytes()
                blobs.append(blob)
                rows = span.shape[0]
                del patches, types, span
                h64 = _image_hash_u64(raw_digest, g)
                _embed_cache.put(ckey, rows, g, blob, h64)
                out.append({"rows": rows, "hash": h64, "grid": g, "ms": round(ms, 1),
                            "bytes": len(raw), "cached": False})
                st = _embed_cache.stats()
                log(f"image {len(raw)} B -> {g[2]}x{g[3]} tokens ({rows} rows{cap_tag}) in {ms:.0f} ms "
                    f"[hits={st['hits']} misses={st['misses']} evict={st['evictions']} "
                    f"res={st['resident_bytes'] / 2**20:.1f}/{st['max_bytes'] / 2**20:.0f} MiB]")
        finally:
            if touched_cuda:
                gc.collect()
                torch.cuda.empty_cache()
    return out, b"".join(blobs)


def recv_exact(s, n):
    b = bytearray()
    while len(b) < n:
        c = s.recv(min(1 << 20, n - len(b)))
        if not c:
            raise ConnectionError("closed")
        b += c
    return bytes(b)


class H(socketserver.BaseRequestHandler):
    def handle(self):
        global _last, _cuda_ready, _cuda_error
        s = self.request
        while True:
            try:
                (n,) = struct.unpack("<I", recv_exact(s, 4))
            except ConnectionError:
                return
            if n > (256 << 20):
                return
            try:
                req = json.loads(recv_exact(s, n))
                if req == {"ping": True}:
                    # Never take the encoder or decoder locks or extend the idle unload timer.
                    # Reply with != {"ok":true} when CUDA failed so /health reports vision unhealthy
                    # and the engine returns 503 vision_unavailable instead of 400 bad image.
                    pong = b'{"ok":true}' if _ping_healthy() else b'{"ok":false,"error":"cuda_unavailable"}'
                    s.sendall(struct.pack("<I", len(pong)) + pong + struct.pack("<Q", 0))
                    continue
                if "videos" in req:
                    try:
                        hdr, data = {"ok": True, "videos": decode_videos(req)}, b""
                    except MediaError:
                        raise
                    except Exception as e:  # noqa: BLE001  (not one of our refusals: its text stays in the log)
                        log("video error:", repr(e))
                        raise MediaError("the video could not be processed") from e
                else:
                    imgs, data = handle(req)
                    hdr = {"ok": True, "images": imgs}
            except Exception as e:  # noqa: BLE001  (client errors go back as 400; CUDA OOM closes socket -> 503)
                log("error:", repr(e))
                if _is_cuda_infra_error(e):
                    _cuda_ready = False
                    _cuda_error = str(e)[:200]
                    return
                hdr, data = {"ok": False, "error": str(e)[:500]}, b""
                if isinstance(e, TooManyRows):
                    hdr["code"] = "too_many_rows"
            _last = time.time()
            j = json.dumps(hdr).encode()
            s.sendall(struct.pack("<I", len(j)) + j + struct.pack("<Q", len(data)) + data)


class S(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def unloader():
    global _model
    while a.idle_unload_s > 0:
        time.sleep(30)
        with _lock:
            if _model is not None and time.time() - _last > a.idle_unload_s:
                _model = None
                torch.cuda.empty_cache()
                st = _embed_cache.stats()
                log(f"idle: weights unloaded (embed cache kept: {st['entries']} entries, {st['resident_bytes'] / 2**20:.1f} MiB)")


if __name__ == "__main__":
    log(f"embed cache: max={_embed_cache.max_bytes / 2**20:.0f} MiB ns={_embed_cache.namespace[:12]}")
    if os.environ.get("VISION_PRELOAD", "0") == "1":
        try:
            load()
        except Exception as e:  # noqa: BLE001  (do not block rank 1 text boot; ping reports unhealthy)
            _cuda_ready = False
            _cuda_error = str(e)[:200]
            log("preload failed (sidecar will report unhealthy on ping):", repr(e))
    threading.Thread(target=unloader, daemon=True).start()
    srv = S((a.host, a.port), H)
    log(f"listening on {a.host}:{a.port}")
    srv.serve_forever()
