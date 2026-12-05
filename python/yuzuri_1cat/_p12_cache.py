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

import json
import os
import shutil
from pathlib import Path
from typing import Any

import torch

FORMAT_VERSION = 1
_MIN_FREE_MARGIN_BYTES = 4 << 30  # Keep at least 4 GiB free after writing.

_DTYPE_NAME = {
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


def has_cache(name: str) -> bool:
    p = _paths(name)
    if p is None:
        return False
    meta_p, bin_p = p
    return meta_p.is_file() and bin_p.is_file()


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
            f"[yuzuri-1cat:p12_cache] skip saving {name} "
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
        print(f"[yuzuri-1cat:p12_cache] save {name} failed: {e}", flush=True)
        return False



_REGISTERED_SLABS: list = []


def pin_exact_host_slab(slab) -> bool:
    """Pin a contiguous CPU uint8 slab via cudaHostRegister (zero power-of-2 waste)."""
    import torch
    if slab.numel() == 0 or not torch.cuda.is_available():
        return False
    try:
        cudart = torch.cuda.cudart()
        rc = cudart.cudaHostRegister(int(slab.data_ptr()), int(slab.numel()), 2)  # cudaHostRegisterMapped
        if int(rc) == 0:
            _REGISTERED_SLABS.append(slab)
            return True
    except Exception:
        pass
    return False


def load_tensors(
    name: str,
    *,
    pin_memory: bool = False,
) -> tuple[dict[str, torch.Tensor | None], dict[str, Any]] | None:
    """Load tensors + metadata from disk cache. Returns None on cache miss or version mismatch."""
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
        total_bytes = int(manifest["total_bytes"])
        if bin_p.stat().st_size != total_bytes:
            return None
        out: dict[str, torch.Tensor | None] = {}
        if pin_memory:
            # Pack all non-empty tensors into one exact-size slab and register via
            # cudaHostRegisterMapped to avoid PyTorch CachingHostAllocator power-of-2
            # rounding (which wastes ~20 GiB across 4 TP workers on large PLE tables).
            align = 256
            offsets: list[tuple[dict, int, int]] = []
            off = 0
            for ent in manifest["tensors"]:
                if ent.get("none") or int(ent["nbytes"]) == 0:
                    continue
                nb = int(ent["nbytes"])
                offsets.append((ent, off, nb))
                off = (off + nb + align - 1) & ~(align - 1)
            slab = torch.empty(off, dtype=torch.uint8, device="cpu") if off > 0 else None
            with open(bin_p, "rb") as f:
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
                    _, o, _ = next(x for x in offsets if x[0]["name"] == k)
                    raw = slab[o : o + nb]
                    got = f.readinto(memoryview(raw.numpy()))
                    if got != nb:
                        return None
                    out[k] = raw.view(dt).view(shape)
            if slab is not None and not pin_exact_host_slab(slab):
                for k, t in list(out.items()):
                    if t is not None and t.numel() > 0:
                        out[k] = t.pin_memory()
        else:
            with open(bin_p, "rb") as f:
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
                    mv = memoryview(raw.numpy())
                    got = f.readinto(mv)
                    if got != nb:
                        return None
                    out[k] = raw.view(dt).view(shape)
        return out, dict(manifest.get("meta") or {})
    except Exception as e:
        print(f"[yuzuri-1cat:p12_cache] load {name} failed ({e}); falling back to on-the-fly", flush=True)
        return None
