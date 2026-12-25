"""Opt-in disk cache for pre-packed p12 weights (PLE, MoE, Embed UVA).

Disabled by default (zero extra disk usage). Enable via:
  YUZURI_1CAT_P12_CACHE_DIR=/path/to/cache   (or P12_CACHE=1 in serve.sh)

Format:
  <cache_dir>/<name>.json  -- manifest with version, metadata, and tensor offsets/shapes/dtypes
  <cache_dir>/<name>.bin   -- contiguous raw tensor payload read via readinto() at NVMe speed

Safety:
  - Atomic .tmp.<pid> -> os.replace() writes (never leaves corrupt half-written files).
  - Free-space guard before writing (skips save cleanly if disk has < needed + 4 GiB free).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

FORMAT_VERSION = 2
_MIN_FREE_MARGIN_BYTES = 4 << 30  # Keep at least 4 GiB free after writing.

_DTYPE_NAME = (
    {
        torch.uint8: "uint8",
        torch.int8: "int8",
        torch.int16: "int16",
        torch.uint16: "uint16",
        torch.int32: "int32",
        torch.int64: "int64",
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
        torch.float32: "float32",
    }
    if torch is not None
    else {}
)
_NAME_DTYPE = {v: k for k, v in _DTYPE_NAME.items()}


def cache_dir() -> Path | None:
    raw = os.environ.get("YUZURI_1CAT_P12_CACHE_DIR", "").strip()
    if not raw or raw in ("0", "false", "off", "no"):
        return None
    return Path(raw)


def _paths(name: str) -> tuple[Path, Path] | None:
    d = cache_dir()
    if d is None:
        return None
    return d / f"{name}.json", d / f"{name}.bin"


def _model_id() -> str:
    """Optional model identity recorded in manifests to prevent cross-model cache reuse."""
    for key in ("KOYORI_MODEL_ID", "YUZURI_1CAT_MODEL_ID", "LLM_FOLD12_MODEL_ID", "MODEL"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return ""


def validate_cache_file(bin_p: Path, *, expected_model_id: str | None = None) -> bool:
    """Verify a <name>.bin + <name>.json cache pair is non-empty, version-matched, and intact."""
    meta_p = bin_p.with_suffix(".json")
    if not (meta_p.is_file() and bin_p.is_file()):
        return False
    try:
        manifest = json.loads(meta_p.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            return False
        if int(manifest.get("version", -1)) != FORMAT_VERSION:
            return False
        total_bytes = int(manifest.get("total_bytes", -1))
        if total_bytes <= 0 or bin_p.stat().st_size != total_bytes:
            return False
        tensors = manifest.get("tensors")
        if not isinstance(tensors, list) or not tensors:
            return False
        want_mid = _model_id() if expected_model_id is None else expected_model_id
        got_mid = str(manifest.get("model_id") or "")
        if want_mid and got_mid and got_mid != want_mid:
            return False
        return True
    except (OSError, ValueError, TypeError):
        return False


def has_cache(name: str) -> bool:
    p = _paths(name)
    if p is None:
        return False
    _, bin_p = p
    return validate_cache_file(bin_p)


def save_tensors(
    name: str,
    tensors: dict[str, torch.Tensor | None],
    meta: dict[str, Any] | None = None,
) -> bool:
    """Atomically save a dict of CPU/CUDA tensors + JSON metadata. Returns True if saved."""
    p = _paths(name)
    if p is None:
        return False
    meta_p, bin_p = p
    meta_p.parent.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    total_bytes = 0
    ordered: list[tuple[str, torch.Tensor]] = []
    for k, t in tensors.items():
        if t is None:
            entries.append({"name": k, "none": True})
            continue
        dt_name = _DTYPE_NAME.get(t.dtype)
        if dt_name is None:
            raise ValueError(f"unsupported dtype for p12 cache: {t.dtype}")
        nb = int(t.numel()) * int(t.element_size())
        entries.append(
            {
                "name": k,
                "none": False,
                "dtype": dt_name,
                "shape": list(t.shape),
                "offset": total_bytes,
                "nbytes": nb,
            }
        )
        total_bytes += nb
        ordered.append((k, t))

    try:
        free_bytes = shutil.disk_usage(meta_p.parent).free
    except OSError:
        free_bytes = 0
    if free_bytes < total_bytes + _MIN_FREE_MARGIN_BYTES:
        print(
            f"[Koyori:p12_cache] skip saving {name} "
            f"(need {total_bytes / (1 << 30):.2f} GiB + 4 GiB margin, "
            f"free {free_bytes / (1 << 30):.2f} GiB)",
            flush=True,
        )
        return False

    pid = os.getpid()
    tmp_bin = bin_p.with_suffix(f".bin.tmp.{pid}")
    tmp_meta = meta_p.with_suffix(f".json.tmp.{pid}")
    try:
        with open(tmp_bin, "wb") as f:
            fd = f.fileno()
            written = 0
            for _, t in ordered:
                if t.numel() == 0:
                    continue
                cpu_t = t.detach().to("cpu", non_blocking=False).contiguous()
                mv = memoryview(cpu_t.view(torch.uint8).numpy())
                f.write(mv)
                written += len(mv)
                if written >= (256 << 20):
                    f.flush()
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    except (AttributeError, OSError):
                        pass
                    written = 0
            f.flush()
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except (AttributeError, OSError):
                pass
        manifest = {
            "version": FORMAT_VERSION,
            "model_id": _model_id(),
            "total_bytes": total_bytes,
            "meta": meta or {},
            "tensors": entries,
        }
        tmp_meta.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp_bin, bin_p)
        os.replace(tmp_meta, meta_p)
        return True
    except Exception as e:
        for tp in (tmp_bin, tmp_meta):
            try:
                tp.unlink(missing_ok=True)
            except OSError:
                pass
        print(f"[Koyori:p12_cache] save {name} failed: {e}", flush=True)
        return False



_REGISTERED_SLABS: list = []


def pin_exact_host_slab(slab) -> bool:
    """Pin any contiguous CPU tensor in-place via cudaHostRegister (zero copy, zero power-of-2 waste)."""
    import torch
    if slab is None or slab.numel() == 0 or not torch.cuda.is_available():
        return False
    if not slab.is_contiguous():
        return False
    nbytes = int(slab.numel() * slab.element_size())
    try:
        cudart = torch.cuda.cudart()
        rc = cudart.cudaHostRegister(int(slab.data_ptr()), nbytes, 2)  # cudaHostRegisterMapped
        if int(rc) == 0:
            _REGISTERED_SLABS.append(slab)
            return True
    except Exception:
        pass
    return False


_IO_POOL: concurrent.futures.ThreadPoolExecutor | None = None
_IO_WORKERS = max(1, min(8, int(os.environ.get("YUZURI_1CAT_P12_CACHE_WORKERS", "4"))))
_PARALLEL_CHUNK_BYTES = 16 << 20   # 16 MiB per parallel preadv slice
_STAGE_CHUNK_BYTES = 16 << 20      # 32 MiB x 2 double-buffered pinned H2D staging per GPU
_H2D_STAGING: dict[int, tuple] = {}


def _get_io_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _IO_POOL
    if _IO_POOL is None:
        _IO_POOL = concurrent.futures.ThreadPoolExecutor(
            max_workers=_IO_WORKERS, thread_name_prefix="p12_io"
        )
    return _IO_POOL


def _fadvise_safe(fd: int, offset: int, length: int, advice_name: str) -> None:
    adv = getattr(os, advice_name, None)
    if adv is None or not hasattr(os, "posix_fadvise"):
        return
    try:
        os.posix_fadvise(fd, offset, length, adv)
    except OSError:
        pass


def _preadv_exact(fd: int, mv: memoryview, file_off: int) -> None:
    want = len(mv)
    done = 0
    if hasattr(os, "preadv"):
        while done < want:
            n = os.preadv(fd, [mv[done:]], file_off + done)
            if n <= 0:
                raise EOFError(f"short preadv at off={file_off + done} ({done}/{want})")
            done += n
    else:
        while done < want:
            chunk = os.pread(fd, want - done, file_off + done)
            if not chunk:
                raise EOFError(f"short pread at off={file_off + done} ({done}/{want})")
            mv[done : done + len(chunk)] = chunk
            done += len(chunk)


def _read_slices_parallel(fd: int, slices: list[tuple[memoryview, int]]) -> None:
    """Zero-copy parallel preadv into target memoryviews (saturates NVMe queue depth)."""
    if not slices:
        return
    total = sum(len(mv) for mv, _ in slices)
    if _IO_WORKERS <= 1 or total < _PARALLEL_CHUNK_BYTES:
        for mv, off in slices:
            _preadv_exact(fd, mv, off)
        return
    work: list[tuple[memoryview, int]] = []
    for mv, off in slices:
        nb = len(mv)
        if nb <= _PARALLEL_CHUNK_BYTES:
            work.append((mv, off))
        else:
            pos = 0
            while pos < nb:
                end = min(nb, pos + _PARALLEL_CHUNK_BYTES)
                work.append((mv[pos:end], off + pos))
                pos = end
    if len(work) <= 1:
        _preadv_exact(fd, work[0][0], work[0][1])
        return
    pool = _get_io_pool()
    futs = [pool.submit(_preadv_exact, fd, mv, off) for mv, off in work]
    for fut in futs:
        fut.result()


def _get_h2d_staging(dev: torch.device):
    dev_idx = dev.index if dev.index is not None else 0
    entry = _H2D_STAGING.get(dev_idx)
    if entry is None:
        buf0 = torch.empty(_STAGE_CHUNK_BYTES, dtype=torch.uint8, pin_memory=True)
        buf1 = torch.empty(_STAGE_CHUNK_BYTES, dtype=torch.uint8, pin_memory=True)
        mv0 = memoryview(buf0.numpy())
        mv1 = memoryview(buf1.numpy())
        stream = torch.cuda.Stream(device=dev)
        ev0 = torch.cuda.Event()
        ev1 = torch.cuda.Event()
        entry = ((buf0, buf1), (mv0, mv1), stream, (ev0, ev1))
        _H2D_STAGING[dev_idx] = entry
    return entry


def release_h2d_staging() -> None:
    """Release reusable pinned H2D double-buffer staging tensors."""
    _H2D_STAGING.clear()


def load_tensors(
    name: str,
    *,
    pin_memory: bool = False,
) -> tuple[dict[str, torch.Tensor | None], dict[str, Any]] | None:
    """Load tensors + metadata from disk cache via parallel zero-copy preadv. Returns None on miss."""
    p = _paths(name)
    if p is None:
        return None
    meta_p, bin_p = p
    if not (meta_p.is_file() and bin_p.is_file()):
        return None
    try:
        manifest = json.loads(meta_p.read_text(encoding="utf-8"))
        if int(manifest.get("version", -1)) != FORMAT_VERSION:
            return None
        want_mid = _model_id()
        got_mid = str(manifest.get("model_id") or "")
        if want_mid and got_mid and got_mid != want_mid:
            return None
        total_bytes = int(manifest["total_bytes"])
        if bin_p.stat().st_size != total_bytes:
            return None
        out: dict[str, torch.Tensor | None] = {}
        slices: list[tuple[memoryview, int]] = []
        slab = None
        if pin_memory:
            # Pack all non-empty tensors into one exact-size slab and register via
            # cudaHostRegisterMapped to avoid PyTorch CachingHostAllocator power-of-2
            # rounding (which wastes ~20 GiB across 4 TP workers on large PLE tables).
            align = 256
            off = 0
            layout: list[tuple[dict, int]] = []
            for ent in manifest["tensors"]:
                if ent.get("none") or int(ent["nbytes"]) == 0:
                    continue
                nb = int(ent["nbytes"])
                layout.append((ent, off))
                off = (off + nb + align - 1) & ~(align - 1)
            slab = torch.empty(off, dtype=torch.uint8, device="cpu") if off > 0 else None
            layout_map = {ent["name"]: o for ent, o in layout}
            for ent in manifest["tensors"]:
                k = ent["name"]
                if ent.get("none"):
                    out[k] = None
                    continue
                dt = _NAME_DTYPE[ent["dtype"]]
                shape = tuple(ent["shape"])
                nb = int(ent["nbytes"])
                if nb == 0:
                    out[k] = torch.empty(shape, dtype=dt, device="cpu")
                    continue
                o = layout_map[k]
                raw = slab[o : o + nb]
                slices.append((memoryview(raw.numpy()), int(ent["offset"])))
                out[k] = raw.view(dt).view(shape)
        else:
            for ent in manifest["tensors"]:
                k = ent["name"]
                if ent.get("none"):
                    out[k] = None
                    continue
                dt = _NAME_DTYPE[ent["dtype"]]
                shape = tuple(ent["shape"])
                nb = int(ent["nbytes"])
                if nb == 0:
                    out[k] = torch.empty(shape, dtype=dt, device="cpu")
                    continue
                raw = torch.empty(nb, dtype=torch.uint8, device="cpu")
                slices.append((memoryview(raw.numpy()), int(ent["offset"])))
                out[k] = raw.view(dt).view(shape)

        fd = os.open(str(bin_p), os.O_RDONLY)
        try:
            _fadvise_safe(fd, 0, total_bytes, "POSIX_FADV_SEQUENTIAL")
            _read_slices_parallel(fd, slices)
            _fadvise_safe(fd, 0, total_bytes, "POSIX_FADV_DONTNEED")
        finally:
            os.close(fd)

        if pin_memory and slab is not None and not pin_exact_host_slab(slab):
            for k, t in list(out.items()):
                if t is not None and t.numel() > 0:
                    out[k] = t.pin_memory()
        return out, dict(manifest.get("meta") or {})
    except Exception as e:
        print(f"[Koyori:p12_cache] load {name} failed ({e}); falling back to on-the-fly", flush=True)
        return None


def load_tensors_to_device(
    name: str,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor | None], dict[str, Any]] | None:
    """Stream cached tensors directly onto a CUDA GPU via parallel preadv + double-buffered async H2D."""
    if not isinstance(device, torch.device):
        device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        loaded = load_tensors(name, pin_memory=False)
        if loaded is None:
            return None
        tmap, meta = loaded
        return {k: (v.to(device) if v is not None else None) for k, v in tmap.items()}, meta

    p = _paths(name)
    if p is None:
        return None
    meta_p, bin_p = p
    if not (meta_p.is_file() and bin_p.is_file()):
        return None
    try:
        manifest = json.loads(meta_p.read_text(encoding="utf-8"))
        if int(manifest.get("version", -1)) != FORMAT_VERSION:
            return None
        want_mid = _model_id()
        got_mid = str(manifest.get("model_id") or "")
        if want_mid and got_mid and got_mid != want_mid:
            return None
        total_bytes = int(manifest["total_bytes"])
        if bin_p.stat().st_size != total_bytes:
            return None

        bufs, mvs, copy_stream, evs = _get_h2d_staging(device)
        out: dict[str, torch.Tensor | None] = {}
        chunks: list[tuple[torch.Tensor, int, int, int]] = []
        for ent in manifest["tensors"]:
            k = ent["name"]
            if ent.get("none"):
                out[k] = None
                continue
            dt = _NAME_DTYPE[ent["dtype"]]
            shape = tuple(ent["shape"])
            nb = int(ent["nbytes"])
            dst = torch.empty(shape, dtype=dt, device=device)
            out[k] = dst
            if nb == 0:
                continue
            dst_u8 = dst.view(torch.uint8).reshape(-1)
            file_base = int(ent["offset"])
            pos = 0
            while pos < nb:
                n = min(_STAGE_CHUNK_BYTES, nb - pos)
                chunks.append((dst_u8, pos, n, file_base + pos))
                pos += n

        fd = os.open(str(bin_p), os.O_RDONLY)
        try:
            _fadvise_safe(fd, 0, total_bytes, "POSIX_FADV_SEQUENTIAL")
            for ci, (dst_u8, pos, n, foff) in enumerate(chunks):
                slot = ci & 1
                evs[slot].synchronize()
                _read_slices_parallel(fd, [(mvs[slot][:n], foff)])
                with torch.cuda.stream(copy_stream):
                    dst_u8[pos : pos + n].copy_(bufs[slot][:n], non_blocking=True)
                    evs[slot].record(copy_stream)
            _fadvise_safe(fd, 0, total_bytes, "POSIX_FADV_DONTNEED")
        finally:
            os.close(fd)

        # Ensure caller's current CUDA stream sees all async H2D writes before returning.
        torch.cuda.current_stream(device).wait_stream(copy_stream)
        return out, dict(manifest.get("meta") or {})
    except Exception as e:
        print(f"[Koyori:p12_cache] load_to_device {name} failed ({e}); falling back to on-the-fly", flush=True)
        return None
