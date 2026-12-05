"""CUDA VMM virtual-address-pinned weight lending for 1Cat-vLLM (ported from yuzuri kt_lend).

Packs target module weights (e.g., MTP draft layer ~0.35 GiB/GPU) into a fixed CUDA VMM
virtual address span backed by a pinned CPU shadow buffer:
- unmap(): cuMemUnmap + cuMemRelease -> frees physical GPU VRAM in <1 ms while preserving
  the exact virtual address baked into FULL_DECODE_ONLY CUDA graphs.
- remap(): cuMemCreate + cuMemMap + cuMemSetAccess + async H2D copy -> restores weights at
  the exact same virtual address (~29 ms for 0.35 GiB over PCIe Gen3 x16) without breaking
  captured CUDA graphs.

Opt-in via YUZURI_1CAT_VMM_LEND_MTP=1.
"""
from __future__ import annotations

import ctypes
import gc
import os
try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from yuzuri_1cat import _features, _finder

HOOK = "vmm_lend"
_features.register(
    HOOK,
    optional=_features.OPT,
    group="sm70_bf16",
    what="CUDA VMM virtual-address-pinned weight lending for MTP/MoE during prefill",
)

CU_MEM_ALLOCATION_TYPE_PINNED = 1
CU_MEM_LOCATION_TYPE_DEVICE = 1
CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0


class _CUMemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUMemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CUMemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", ctypes.c_uint64),
    ]


class _CUMemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _CUMemLocation), ("flags", ctypes.c_int)]


_CU = None


def _cu():
    global _CU
    if _CU is None:
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuMemGetAllocationGranularity.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(_CUMemAllocationProp),
            ctypes.c_int,
        ]
        lib.cuMemAddressReserve.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        lib.cuMemAddressFree.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
        lib.cuMemCreate.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(_CUMemAllocationProp),
            ctypes.c_uint64,
        ]
        lib.cuMemMap.argtypes = [
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        lib.cuMemSetAccess.argtypes = [
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.POINTER(_CUMemAccessDesc),
            ctypes.c_size_t,
        ]
        lib.cuMemUnmap.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
        lib.cuMemRelease.argtypes = [ctypes.c_uint64]
        lib.cuMemcpyHtoDAsync_v2.argtypes = [
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        _CU = lib
    return _CU


def _chk(rc: int, op: str) -> None:
    if rc != 0:
        raise RuntimeError(f"[yuzuri-1cat:vmm_lend] {op} failed with CUresult={rc}")


class _CudaArrayView:
    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


class VmmWeightSpan:
    """Single virtual-address-pinned CUDA VMM span holding a module CUDA tensors."""

    def __init__(self, device_index: int, min_bytes: int = 1 << 20):
        self.device_index = int(device_index)
        self.device = torch.device("cuda", self.device_index)
        self.min_bytes = int(min_bytes)
        self.va = 0
        self.size = 0
        self.handle = 0
        self.mapped = False
        self.host_shadow: torch.Tensor | None = None
        self.span_u8: torch.Tensor | None = None
        self._prop = _CUMemAllocationProp()
        self._prop.type = CU_MEM_ALLOCATION_TYPE_PINNED
        self._prop.requestedHandleTypes = 0
        self._prop.location = _CUMemLocation(CU_MEM_LOCATION_TYPE_DEVICE, self.device_index)
        self._access = _CUMemAccessDesc(
            _CUMemLocation(CU_MEM_LOCATION_TYPE_DEVICE, self.device_index),
            CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        )

    def bind_module(self, mod: torch.nn.Module, exclude_ptrs: set[int] | None = None) -> float:
        """Pack all contiguous CUDA params & buffers >= min_bytes into one VMM span."""
        excl = exclude_ptrs or set()
        items: list[tuple[str, object, torch.Tensor]] = []
        seen: set[int] = set()
        for name, p in mod.named_parameters():
            if p.is_cuda and p.is_contiguous() and p.numel() * p.element_size() >= self.min_bytes:
                ptr = p.data_ptr()
                if ptr not in seen and ptr not in excl:
                    seen.add(ptr)
                    items.append(("param", p, p.data))
        for name, b in mod.named_buffers():
            if b.is_cuda and b.is_contiguous() and b.numel() * b.element_size() >= self.min_bytes:
                ptr = b.data_ptr()
                if ptr not in seen and ptr not in excl:
                    seen.add(ptr)
                    items.append(("buf", b, b.data))
        if not items:
            return 0.0

        cu = _cu()
        gran = ctypes.c_size_t(0)
        _chk(
            cu.cuMemGetAllocationGranularity(
                ctypes.byref(gran), ctypes.byref(self._prop), CU_MEM_ALLOC_GRANULARITY_MINIMUM
            ),
            "cuMemGetAllocationGranularity",
        )
        g = max(1, int(gran.value))

        align = 256
        offsets: list[tuple[int, int]] = []
        off = 0
        for _, _, t in items:
            nb = t.numel() * t.element_size()
            offsets.append((off, nb))
            off = (off + nb + align - 1) & ~(align - 1)
        total_aligned = ((off + g - 1) // g) * g

        host = torch.empty(total_aligned, dtype=torch.uint8, pin_memory=True)
        torch.cuda.synchronize(self.device)
        for (_, _, t), (o, nb) in zip(items, offsets):
            host[o : o + nb].copy_(t.view(torch.uint8).reshape(-1).to("cpu"))

        va = ctypes.c_uint64(0)
        _chk(cu.cuMemAddressReserve(ctypes.byref(va), total_aligned, g, 0, 0), "cuMemAddressReserve")
        self.va = int(va.value)
        self.size = total_aligned
        self.host_shadow = host
        self.span_u8 = torch.as_tensor(_CudaArrayView(self.va, self.size), device=self.device)

        self.remap()

        for (kind, obj, t), (o, nb) in zip(items, offsets):
            view = self.span_u8[o : o + nb].view(t.dtype).view(t.shape)
            obj.data = view
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        return self.size / (1 << 20)

    def unmap(self) -> None:
        if not self.mapped or self.va == 0:
            return
        torch.cuda.synchronize(self.device)
        cu = _cu()
        _chk(cu.cuMemUnmap(self.va, self.size), "cuMemUnmap")
        _chk(cu.cuMemRelease(self.handle), "cuMemRelease")
        self.handle = 0
        self.mapped = False

    def remap(self, stream=None) -> None:
        if self.mapped or self.va == 0:
            return
        torch.cuda.empty_cache()
        cu = _cu()
        h = ctypes.c_uint64(0)
        rc = cu.cuMemCreate(ctypes.byref(h), self.size, ctypes.byref(self._prop), 0)
        if rc == 2:
            gc.collect()
            torch.cuda.empty_cache()
            rc = cu.cuMemCreate(ctypes.byref(h), self.size, ctypes.byref(self._prop), 0)
        _chk(rc, "cuMemCreate")
        _chk(cu.cuMemMap(self.va, self.size, 0, h.value, 0), "cuMemMap")
        _chk(cu.cuMemSetAccess(self.va, self.size, ctypes.byref(self._access), 1), "cuMemSetAccess")
        s_ptr = ctypes.c_void_p(0 if stream is None else int(stream.cuda_stream))
        _chk(
            cu.cuMemcpyHtoDAsync_v2(
                self.va, ctypes.c_void_p(self.host_shadow.data_ptr()), self.size, s_ptr
            ),
            "cuMemcpyHtoDAsync_v2",
        )
        torch.cuda.synchronize(self.device)
        self.handle = int(h.value)
        self.mapped = True


_MTP_SPANS: list[VmmWeightSpan] = []


def unmap_all_mtp() -> None:
    for s in _MTP_SPANS:
        if s.mapped:
            s.unmap()


def remap_all_mtp() -> None:
    for s in _MTP_SPANS:
        if not s.mapped:
            s.remap(torch.cuda.current_stream(s.device))


def _enabled() -> bool:
    return os.environ.get("YUZURI_1CAT_VMM_LEND_MTP", "0") == "1"


def _hook_proposer(m) -> None:
    if not _enabled():
        return
    cls = getattr(m, "SpecDecodeBaseProposer", None)
    if cls is None or getattr(cls, "_yuzuri_vmm_lend_wrapped", False):
        return
    orig_load = getattr(cls, "load_model", None)
    orig_propose = getattr(cls, "propose", None)
    orig_dummy = getattr(cls, "dummy_run", None)
    if orig_load is None or orig_propose is None:
        return

    def _load_model(self, target_model, *args, **kwargs):
        res = orig_load(self, target_model, *args, **kwargs)
        model = getattr(self, "model", None)
        if model is not None and torch.cuda.is_available():
            excl = {p.data_ptr() for p in target_model.parameters() if p.is_cuda}
            excl.update(b.data_ptr() for b in target_model.buffers() if b.is_cuda)
            dev_idx = torch.cuda.current_device()
            span = VmmWeightSpan(dev_idx)
            mb = span.bind_module(model, exclude_ptrs=excl)
            if mb > 0:
                _MTP_SPANS.append(span)
                print(
                    f"[yuzuri-1cat:vmm_lend] bound MTP model ({mb:.1f} MiB) to fixed CUDA VMM span",
                    flush=True,
                )
        return res

    def _propose(self, *args, **kwargs):
        remap_all_mtp()
        return orig_propose(self, *args, **kwargs)

    cls.load_model = _load_model
    cls.propose = _propose
    if orig_dummy is not None:
        def _dummy_run(self, *args, **kwargs):
            remap_all_mtp()
            return orig_dummy(self, *args, **kwargs)
        cls.dummy_run = _dummy_run
    cls._yuzuri_vmm_lend_wrapped = True


def _hook_runner(m) -> None:
    if not _enabled():
        return
    cls = getattr(m, "GPUModelRunner", None)
    if cls is None or getattr(cls, "_yuzuri_vmm_runner_wrapped", False):
        return
    orig_profile = getattr(cls, "profile_run", None)
    orig_exec = getattr(cls, "execute_model", None)
    if orig_profile is not None:
        def _profile_run(self, *args, **kwargs):
            unmap_all_mtp()
            try:
                return orig_profile(self, *args, **kwargs)
            finally:
                remap_all_mtp()
        cls.profile_run = _profile_run
    # Keep MTP mapped during execute_model so CUDA graphs and drafter prepare steps
    # never touch an unmapped VMM VA; unmapping during profile_run already frees 352 MiB
    # for larger max_num_batched_tokens (2048/4096) and KV cache headroom.
    cls._yuzuri_vmm_runner_wrapped = True


_finder.after_import("vllm.v1.spec_decode.llm_base_proposer", _hook_proposer, hook_name=HOOK)
_finder.after_import("vllm.v1.worker.gpu_model_runner", _hook_runner, hook_name=HOOK)
