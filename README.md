# v100-p12-bf16

**Model-agnostic 12-bit exact BF16 (`p12`) linear & MoE runtime + native SM70 FlashDecoding & 2-tier KV overflow for Tesla V100 (SM70).**

Point `MODEL=` at **any unmodified Hugging Face BF16 `safetensors` checkpoint** — Dense, Hybrid (GDN/Mamba + Attention), or Mixture-of-Experts (3D fused or 2D per-expert) — and serve it on Tesla V100 GPUs with ~25% weight VRAM reduction, zero offline conversion, and native SM70 CUDA kernels.

Even models that **physically exceed total GPU VRAM in raw BF16** (such as **Qwen3.5-35B-A3B at 67.0 GB BF16 on 64 GB 4× V100-16GB**) fit cleanly with >120K pure-GPU `float16` KV cache and run at **139.5 tok/s** decode / **1,305 tok/s** cold prefill.

---

## Measured Results on 4× Tesla V100-SXM2-16GB (64 GB Total VRAM, 1Cat-vLLM 1.5.4)

All benchmarks run on unmodified BF16 `safetensors` checkpoints with cold prefill verified (`cached_tokens == 0` via `tools/bench.py`):

| Model | Architecture | Raw BF16 | Packed / GPU | GPU KV Pool | Short Decode | Long-Context (Cold Prefill / Decode / Needle) |
|---|---|---:|---:|---:|---:|---|
| **Qwen3.5-35B-A3B** | 256-expert MoE + GDN | **67.0 GB** *(>64 GB!)* | **13.05 GiB** | **122K** FP16 (100% GPU) | **139.5 tok/s** (no MTP) | 12K: `1,305` / `123.8` PASS · 43K: `1,273` / `98.3` PASS · 93K: `1,174` / `70.7` PASS |
| **Gemma 4 26B-A4B-it** | 128-expert MoE | 48.1 GB | **9.92 GiB** | **429K** FP16 (100% GPU) | **175.3 tok/s** (no MTP) | — |
| **Gemma 4 31B-it** | Dense (SWA + Global) | 62.1 GB | **11.6 GiB** | **78K** FP16 / **256K** FP8+RAM | **51.8 tok/s** (no MTP) · **102.6–125.2 tok/s** (MTP3) | 12K: `1,710` / `45.5` PASS · 93K: `1,004` / `34.4` PASS · 141K: `825` / `30.0` PASS |
| **Qwen3.8-27B** | Dense Hybrid (GDN + Full) | 52.0 GB | **11.08 GiB** | **295K** FP16 (171K GPU + RAM) | **70.2–86.8 tok/s** (built-in MTP3) | 11K: `2,529` / `62.0` PASS · 37K: `1,936` / `43.6` PASS · 78K: `1,325` / `30.6` PASS |

*Bandwidth context: On 4× V100 (`3,193 GB/s` measured HBM2 read), Gemma 4 31B `p12` No-MTP (`51.83 tok/s`) achieves ~75% of `p12`'s own ~`68.7 tok/s` pure-read ceiling (1.5 B/weight). On MoE models (`Qwen3.5-35B-A3B`), `p12_moe` runs all 40 layers in `1.09 ms` (`M=1`) / `2.58 ms` (`M=4`, `585 GB/s`), and prefill runs at `3.53 ms/layer` (`3,627 tok/s` MoE-only).*

---

## Precision Scope (What Is and Isn't Bit-Exact)

- **Packed linear & MoE expert weights**: Stored bit-for-bit in 12-bit `p12` exponent planes + CSR escape tables (`-0.0` normalized to `+0.0`). Directly verified on V100 GPU by `tests/test_p12_roundtrip.py` and `tests/test_p12_moe_roundtrip.py` (`pack_gpu()` / `pack_moe_gpu()` → CUDA `unpack_bf16_u16` / `p12_moe_unpack_bf16_u16`: **0 bit mismatches**, including sub-FP16-range `1e-20` and `1e8` outliers).
- **Decode path (`M <= 12` linear, `M <= 16` MoE)**: `decode_p12` reconstructs every packed BF16 weight bit identically into FP32 in registers and accumulates in FP32 (no FP16 truncation of packed weights).
- **Prefill path (`M > 12` linear, `M > 16` MoE)**: Unpacks into a small reusable FP16 scratch buffer (≤ 24 MB for MoE via chunked `p12_moe_unpack_range_h16` + `torch.bmm`) for cuBLAS FP16 Tensor Core GEMM (values outside FP16 normal/subnormal range flush/clamp during prefill).
- **Non-packed tensors & activations**: Embeddings, RMSNorm weights, `lm_head`, and activations run in `--dtype half` (FP16).

---

## Model-Agnostic Architecture

All components attach via seam-checked runtime hooks (`python/yuzuri_1cat/_seam.py`) that verify upstream method signatures at import time and automatically step aside if the serving engine already carries the same feature:

1. **`p12_linear` + `csrc/p12_v2.cu`** — Hooks `UnquantizedLinearMethod` (any Dense / Hybrid / MoE linear layer), `ParallelLMHead` (128-bit `uint4` FP16 GEMV at `890 GB/s`), and standard SwiGLU/GeGLU MLPs (`LlamaMLP`, `Qwen2MLP`, `Qwen3MLP`, `Qwen2MoeMLP`, `Gemma4MLP`). Warp-parallel CSR escape accumulation, batched `M=1..16` decode GEMV, 0 bytes spill.
2. **`p12_moe` + `csrc/p12_moe.cu`** — Hooks `UnquantizedFusedMoEMethod` for any gated MoE (`is_act_and_mul=True`, `has_bias=False`, `H, N % 16 == 0`). Supports both **3D fused** (Gemma 4, Qwen3.5) and **2D per-expert** (Qwen MTP, Mixtral) checkpoint layouts with lazy per-layer CPU allocation and immediate GPU packing (avoids host RAM OOM on 67 GB+ models).
   - Decode (`M <= 16`): 0-spill 2-kernel fused MoE GEMV (`k_p12_moe_w13_act` + `k_p12_moe_w2_reduce`, no `atomicAdd`).
   - Prefill (`M > 16`): single `argsort` + `bincount` + chunked `p12_moe_unpack_range_h16` (≤ 24 MB scratch) + `torch.bmm` (`11.7×` faster than per-expert loops).
3. **`sm70_fp8_decode` + `csrc/sm70_fp8_decode.cu`** — Native SM70 FlashDecoding CUDA kernel for both `float16` and `fp8_e5m2` (`__byte_perm` unpack, 0 bytes spill), with multi-query causal verification (`q_len <= 8`) for MTP.
4. **`triton_gemm_prefill` & `triton_decode_segments`** — Blocked cuBLAS FP16 GEMM prefill attention and dynamic split-K scaling for low KV-head counts on SM70.
5. **`cpu_overflow_kv` & `hybrid_kv_page_scale`** — O(1) GPU-first 2-tier pinned-RAM KV overflow (`0` CPU traffic until GPU KV fills) and power-of-2 hybrid KV block scaling.

---

## Requirements

- **GPUs**: Tesla V100 (`sm_70`, 16 GB or 32 GB; also builds for any CUDA arch via `CUDA_ARCH=sm_XX`).
- **Runtime**: [1Cat-vLLM 1.5.4](https://github.com/1CatAI/1Cat-vLLM) (or compatible vLLM with `TRITON_ATTN` seams) + CUDA Toolkit (`nvcc`).
- **Model**: Any unmodified Hugging Face BF16 `safetensors` checkpoint.

## Quickstart

```bash
git clone https://github.com/05yuki/v100-p12-bf16.git
cd v100-p12-bf16

# 1. Build all 3 CUDA libraries (libp12_v2.so, libp12_moe.so, libsm70_fp8_decode.so)
#    and run all 14 CPU + real-GPU bit-exact unit tests
./setup.sh

# 2. Serve ANY BF16 model (auto-detects MoE, VL, Hybrid, GPU count from config.json)
MODEL=/path/to/Qwen3.5-35B-A3B CTX=114688 CHUNK=512 ./serve.sh
MODEL=/path/to/gemma-4-26B-A4B-it CTX=131072 ./serve.sh
MODEL=/path/to/gemma-4-31B-it KVD=fp8_e5m2 CTX=262144 OVERFLOW_KV_GB=1.0 ./serve.sh
MODEL=/path/to/Qwen3.8-27B MTP=3 KVD=float16 CTX=262144 OVERFLOW_KV_GB=2.2 ./serve.sh

# 3. Verify cold prefill (cached_tokens == 0), decode speed, and needle recall
python3 tools/bench.py --url http://127.0.0.1:8000 --model <served-name> --lengths 12K,40K,85K
```

## Repository Layout

- `csrc/p12_v2.cu` — 12-bit BF16 linear kernels (`gemv_p12_h16`, fused `gate_up+act`, `lm_head`, `unpack_h16`, bit-exact `unpack_bf16_u16`)
- `csrc/p12_moe.cu` — 12-bit BF16 MoE kernels (`p12_moe_fwd_h16`, `p12_moe_unpack_range_h16`, bit-exact `p12_moe_unpack_bf16_u16`)
- `csrc/sm70_fp8_decode.cu` — Native SM70 multi-query FlashDecoding (`float16` & `fp8_e5m2`)
- `python/yuzuri_1cat/` — Seam-checked runtime hooks loaded via `sitecustomize.py`
- `tests/` — 14 unit tests including real-GPU bit-exact linear & MoE verification (`14/14 PASS` on V100)
- `setup.sh` — Builds all 3 `.so` libraries and runs tests
- `serve.sh` — Model-agnostic launcher with `config.json` auto-detection
- `tools/bench.py` — Cold prefill (`cached_tokens == 0` verified), decode, and needle recall benchmark

## License

Apache-2.0 — see [LICENSE](LICENSE).
