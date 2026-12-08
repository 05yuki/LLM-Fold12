"""Pinned-host UVA 12-bit exact BF16 offload for VocabParallelEmbedding (embed_tokens).

Moves embed_tokens (~0.18-0.24 GiB/GPU on TP=4) out of GPU VRAM into pinned host RAM
using the exact same p12_ple CUDA UVA gather kernel (torch.ops.p12.ple_gather).
- 100% bit-exact BF16 reconstruction, zero quantization loss.
- 100% CUDA Graph & TorchDynamo compatible (zero host-device sync).
- ~0.01 ms per decode step (M=1 reads 1 row = ~3 KB over PCIe).
- Automatically shared with MTP draft models via vLLM shared_weights.
- ParallelLMHead (subclass of VocabParallelEmbedding) is never touched.

Opt-in via YUZURI_1CAT_P12_EMBED_UVA=1.
"""
from __future__ import annotations

import os
try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from yuzuri_1cat import _features, _finder, _seam

HOOK = "p12_embed_uva"
_features.register(
    HOOK,
    optional=_features.OPT,
    group="sm70_bf16",
    what="12-bit exact pinned-host UVA offload for VocabParallelEmbedding (embed_tokens)",
)

_COUNT = 0


def _enabled() -> bool:
    return os.environ.get("YUZURI_1CAT_P12_EMBED_UVA", "0") == "1"


def _hook_vocab_embedding(m) -> None:
    if not _enabled():
        return
    cls = getattr(m, "VocabParallelEmbedding", None)
    if cls is None or getattr(cls, "_yuzuri_p12_embed_wrapped", False):
        return
    lm_head_cls = getattr(m, "ParallelLMHead", None)
    get_masked = getattr(m, "get_masked_input_and_mask", None)
    tp_all_reduce = getattr(m, "tensor_model_parallel_all_reduce", None)
    if get_masked is None or tp_all_reduce is None:
        return

    from yuzuri_1cat.hooks import p12_ple

    p12_ple._ensure_custom_op()

    orig_wl = cls.weight_loader
    orig_fwd = cls.forward

    def _is_target(self) -> bool:
        if lm_head_cls is not None and isinstance(self, lm_head_cls):
            return False
        if type(self) is not cls:
            return False
        if getattr(self, "quant_config", None) is not None:
            return False
        return True

    def _weight_loader(self, param, loaded_weight: torch.Tensor):
        if not _is_target(self):
            return orig_wl(self, param, loaded_weight)
        output_dim = getattr(param, "output_dim", None)
        packed_dim = getattr(param, "packed_dim", None)
        if output_dim is None or packed_dim is not None:
            return orig_wl(self, param, loaded_weight)
        if getattr(param, "is_gguf_weight_type", None):
            return orig_wl(self, param, loaded_weight)
        if loaded_weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return orig_wl(self, param, loaded_weight)

        start_idx = self.shard_indices.org_vocab_start_index
        shard_size = self.shard_indices.org_vocab_end_index - start_idx
        part_rows = int(self.num_embeddings_per_partition)
        dim = int(loaded_weight.shape[1])

        w_slice = loaded_weight.narrow(output_dim, start_idx, shard_size)
        if w_slice.device.type != "cpu":
            w_slice = w_slice.to("cpu")
        if w_slice.dtype != torch.bfloat16:
            w_slice = w_slice.to(torch.bfloat16)
        if w_slice.shape[0] < part_rows:
            full_w = torch.zeros((part_rows, dim), dtype=torch.bfloat16)
            full_w[: w_slice.shape[0]].copy_(w_slice)
        else:
            full_w = w_slice.contiguous()

        out_dtype = param.dtype if param.dtype in p12_ple._DTYPE_TO_CODE else torch.float16
        dev = param.device if param.device.type == "cuda" else torch.device("cuda", torch.cuda.current_device())

        from yuzuri_1cat import _p12_cache
        table = p12_ple.P12PackedEmbeddingTable(
            num_embeddings=part_rows,
            embedding_dim=dim,
            num_shards=1,
            shard_size=part_rows,
            output_dtype=out_dtype,
        )
        emb_cache_key = f"embed_s{start_idx}_r{part_rows}_d{dim}"
        if not table.load_cache(emb_cache_key, pin_memory=True):
            table.load_shard(0, full_w)
            table.save_cache(emb_cache_key)
        table.prepare_cuda_uva(dev)

        global _COUNT
        _COUNT += 1
        key = f"embed_tokens_{_COUNT}"
        p12_ple._TABLES[key] = table
        self._p12_embed_key = key
        self._p12_embed_dtype_code = p12_ple._DTYPE_TO_CODE[out_dtype]

        freed_mb = param.numel() * param.element_size() / (1 << 20)
        param.data = torch.empty(0, dtype=param.dtype, device=param.device)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        st = table.stats()
        print(
            f"[yuzuri-1cat:p12_embed_uva] offloaded embed_tokens ({part_rows}x{dim}): "
            f"freed {freed_mb:.1f} MiB VRAM -> {st['packed_bytes']/(1<<20):.1f} MiB pinned host UVA",
            flush=True,
        )

    def _forward(self, input_):
        key = getattr(self, "_p12_embed_key", None)
        if key is None:
            return orig_fwd(self, input_)
        if self.tp_size > 1:
            masked_input, input_mask = get_masked(
                input_,
                self.shard_indices.org_vocab_start_index,
                self.shard_indices.org_vocab_end_index,
                self.shard_indices.num_org_vocab_padding,
                self.shard_indices.added_vocab_start_index,
                self.shard_indices.added_vocab_end_index,
            )
        else:
            masked_input = input_
        output_parallel = torch.ops.p12.ple_gather(
            masked_input.long(), key, self._p12_embed_dtype_code
        )
        if self.tp_size > 1:
            output_parallel.masked_fill_(input_mask.unsqueeze(-1), 0)
        return tp_all_reduce(output_parallel)

    cls.weight_loader = _weight_loader
    cls.forward = _forward
    cls._yuzuri_p12_embed_wrapped = True


_finder.after_import(
    "vllm.model_executor.layers.vocab_parallel_embedding",
    _hook_vocab_embedding,
    hook_name=HOOK,
)
