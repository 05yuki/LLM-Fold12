"""GPU-first 2-tier KV block pool with automatic emergency CPU Pinned RAM overflow.

Backward-compatible facade over the modular ``yuzuri_1cat.hooks.cpu_overflow``
subpackage:
  - ``cpu_overflow._shm_p12``: shared state, p12 overflow codec, 2-rank memfd+PMD shm, block split
  - ``cpu_overflow._core_seams``: vLLM kv_cache_utils, block_pool, V1/V2 runner, Triton/FlashV100 hooks
  - ``cpu_overflow._qsa_hot_cache``: per-layer 4-token-span QSA GPU hot cache & C++ bridge loader
  - ``cpu_overflow._qsa_seam``: Seam 6 Qwen4Exp QSA sparse overflow attention hook
  - ``cpu_overflow._v2_graphs``: V2 ModelRunner, QSA-split FULL CUDA graphs, Eagle multistep reuse
"""
from yuzuri_1cat import _finder
from yuzuri_1cat.hooks.cpu_overflow._core_seams import (
    _gather_chunk_kv,
    _hook_attn_utils_v2,
    _hook_block_pool,
    _hook_flash_v100,
    _hook_kv_planning,
    _hook_kv_utils,
    _hook_runner,
    _hook_triton_attn,
    overflow_attention_req,
)
from yuzuri_1cat.hooks.cpu_overflow._qsa_hot_cache import (
    _QSA_PROF,
    _QSA_SPAN_CACHE,
    _QSA_SPAN_GPU_STAGE,
    _QSA_SPAN_PIN_RING,
    _QSA_STAGE_CACHE,
    _QsaSpanHotCache,
    _load_qsa_span_lib,
)
from yuzuri_1cat.hooks.cpu_overflow._qsa_seam import _hook_qwen4_qsa
from yuzuri_1cat.hooks.cpu_overflow._shm_p12 import (
    HOOK,
    _STATE,
    _AlignedShmRegion,
    _alloc_cpu_overflow,
    _compute_split_for_config,
    _cpu_ovf_p12_enabled,
    _cpu_ovf_shm_enabled,
    _get_tp_kv_sharing_info,
    _host_avail_bytes,
    _is_cuda_capturing,
    _is_gpu_pinned_kv_tensor,
    _map_shared_shm,
    _overflow_bytes,
    _p12_ovf_tok_bytes,
    _read_cpu_overflow_blocks,
    _recv_shm_fds,
    _send_shm_fds,
    _shm_avail_bytes,
    _shmem_has_thp,
    _stage_cpu_overflow_blocks_to_gpu,
    _sync_shm_write_py,
    _use_pinned_overflow,
    _write_cpu_overflow_slots,
    compute_split,
    logger,
)
from yuzuri_1cat.hooks.cpu_overflow._v2_graphs import (
    _hook_eagle_speculator,
    _hook_v2_cudagraph,
    _hook_v2_model_runner,
)

_finder.after_import("vllm.v1.core.kv_cache_utils", _hook_kv_utils, hook_name=HOOK)
_finder.after_import("vllm.v1.core.kv_cache_planning", _hook_kv_planning, hook_name=HOOK)
_finder.after_import("vllm.v1.core.block_pool", _hook_block_pool, hook_name=HOOK)
_finder.after_import("vllm.v1.worker.gpu_model_runner", _hook_runner, hook_name=HOOK)
_finder.after_import("vllm.v1.worker.gpu.attn_utils", _hook_attn_utils_v2, hook_name=HOOK)
_finder.after_import("vllm.v1.attention.backends.triton_attn", _hook_triton_attn, hook_name=HOOK)
_finder.after_import("vllm.v1.attention.backends.flash_v100.impl", _hook_flash_v100, hook_name=HOOK)
_finder.after_import("vllm.models.qwen4_exp.nvidia.qsa", _hook_qwen4_qsa, hook_name=HOOK)
_finder.after_import("vllm.v1.worker.gpu.model_runner", _hook_v2_model_runner, hook_name=HOOK)
_finder.after_import("vllm.v1.worker.gpu.cudagraph_utils", _hook_v2_cudagraph, hook_name=HOOK)
_finder.after_import("vllm.v1.worker.gpu.spec_decode.eagle.speculator", _hook_eagle_speculator, hook_name=HOOK)
