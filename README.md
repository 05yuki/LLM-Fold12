# LLM-Fold12

**Bit-exact 12-bit BF16 (`p12`) linear & MoE weights + 12-bit BF16-precision KV cache (`p12-KV`) for unmodified Hugging Face BF16 checkpoints — runtime-verified on 4× V100 (`sm_70`) and RTX 5070 Ti (`sm_120` Blackwell), with `sm_75`–`sm_90` compile-verified in CI.**

> **Naming & Spec**: The repository is **LLM-Fold12**; its Python package is `yuzuri_1cat` and runtime environment variables use the `YUZURI_1CAT_*` prefix (with legacy `P12_*` aliases kept for compatibility). See [FORMAT.md](FORMAT.md) for the exact bit-level `p12` / `p12-KV` specification.

Point `MODEL=` at **any unmodified Hugging Face BF16 `safetensors` checkpoint** — Dense, Hybrid (GDN/Mamba + Attention), or Mixture-of-Experts (3D fused or 2D per-expert) — and serve it with ~25% weight VRAM reduction, zero offline conversion, and automatic per-architecture dispatch:

- **SM70 / SM75 (Volta / Turing — end-to-end verified on 4× V100)**: Runs in **`--dtype half`** with bit-exact BF16 → FP32 decode GEMV/MoE kernels, BF16-precision `p12-KV` cache, native SM70 FlashDecoding (`float16` & `fp8_e5m2`), blocked cuBLAS FP16 GEMM prefill, and dynamic SM-count split-K scaling.
- **SM80+ (Ampere / Ada / Hopper / Blackwell — kernel & bit-exact verified on RTX 5070 Ti `sm_120`, `36/36 PASS`)**: Dispatches **`--dtype bfloat16`** with native BF16 I/O decode (`gemv_p12_bf16`, `gemv_p12_bf16_act_m`, `p12_moe_fwd_bf16`) and bit-exact BF16 unpack (`unpack_bf16_u16`, `p12_moe_unpack_range_bf16`) into BF16 Tensor Core cuBLAS alongside vLLM's default FlashAttention-2/3. On **RTX 5070 Ti (`sm_120`, 70 SMs, CUDA 13.1)**, `gemv_p12_bf16` `[14336 × 5120]` reaches **`0.136 ms` (`808 GB/s`)** — **`1.28×` faster (`M=1`) / `1.33×` faster (`M=4`)** than raw BF16 cuBLAS (`0.174 ms` / `0.181 ms`) with 0 bit mismatches and 25% less weight VRAM; 4D upstream-layout `p12-KV` BF16 at 98K context (`D=256, Hq=4, Hkv=1`) runs in **`0.335 ms`** (`q_len=1`) / **`0.369 ms`** (`q_len=4`, `0.092 ms/tok`, `0` drops).

### Why Bit-Exact BF16 Weights Instead of 4-Bit Quantization?

On 4× V100, 4-bit quantized paths such as NVFP4 + DFlash2 in 1Cat-vLLM reach ~260 tok/s on Qwen3.8-27B by cutting weight bandwidth 4×, at the cost of offline quantization/calibration, reduced weight precision, and maintaining a matched draft model. **LLM-Fold12 targets the opposite point on the Pareto frontier**: serving **exact, unmodified Hugging Face BF16 weights** (`0` weight bit mismatches) directly from `safetensors` on day 0 with zero offline conversion and zero calibration data — for workloads sensitive to weight quantization (long-context recall, code/math, delicate MoE routing) and for models like Qwen3.5-35B-A3B (67.0 GB BF16) or Gemma 4 31B (62.1 GB BF16) that physically cannot fit in 64 GB raw BF16/FP16 VRAM.

---

## Measured Results on 4× Tesla V100-SXM2-16GB (64 GB Total VRAM, 1Cat-vLLM 1.5.4)

All benchmarks run on unmodified BF16 `safetensors` checkpoints with cold prefill verified (`cached_tokens == 0` via `tools/bench.py`):

| Model | Architecture | Raw BF16 | Stock 1Cat-vLLM (FP16, same 4× V100) | LLM-Fold12 Packed / GPU | GPU KV Pool | Short Decode | Long-Context (Cold Prefill / Decode / Needle) |
|---|---|---:|---|---:|---:|---:|---|
| **Qwen3.5-35B-A3B** | 256-expert MoE + GDN | **67.0 GB** *(>64 GB!)* | **OOM** *(exceeds 64 GB VRAM)* | **12.45 GiB** | **209K** `p12-KV` (100% GPU) | **125–139 tok/s** (no MTP) | 13K: `1,394` / `127.0` PASS · 42K: `1,350` / `108.0` PASS · 97.5K: `1,181` / `87.9` PASS |
| **Gemma 4 26B-A4B-it** | 128-expert GeGLU MoE (SWA + Global) | 48.1 GB | `12.27 GiB/GPU` · `182K` KV · `41.6 tok/s` *(3-run median; **PPL 498,795**, gibberish from BF16→FP16 overflow)* | **9.92 GiB** | **469K–472K** `p12-KV` (100% GPU) | **155.8 tok/s** (no MTP) | 12K: `2,635` / `140.5` PASS · 40K: `2,504` / `142.3` PASS · 93.7K: `2,119` / `147.5` PASS |
| **Gemma 4 31B-it** | Dense (SWA `D=256` + Global `D=512`) | 62.1 GB | **OOM** *(62.1 GB raw > usable VRAM)* | **11.76 GiB** | **114K–125K** `p12-KV` (100% GPU) | **42.1–51.8 tok/s** (no MTP) | 12K: `1,372` / `39.5` PASS · 40K: `1,436` / `37.2` PASS · 79.3K: `1,131` / `34.9` PASS |
| **Qwen3.8-27B** | Dense Hybrid (GDN + Full) | 52.0 GB | **OOM** *(loads `14.51 GiB/GPU`, CUDA OOM at profile)* | **11.05 GiB** | **202K** `p12-KV` (100% GPU, no RAM) | **72.6 tok/s** (built-in MTP3) | 13K: `2,537` / `97.9` PASS · 42K: `1,912` / `89.5` PASS · 82.5K: `1,415` / `67.4` PASS |

*Same-hardware `p12-KV` vs FP16-KV A/B on `Gemma 4 26B-A4B-it` (`TP=4, --dtype half, --no-async-scheduling, CTX=65536`, 3-run median with `p12` weights): `p12` weights + FP16 KV gives `370K` KV (`94.0 tok/s`, `PPL 96.97` on a 228-token technical completion prompt) vs `p12` weights + `p12-KV` giving `472K` KV at `UTIL=0.92` (`+27.8%` KV capacity, `101.2 tok/s`, `PPL 62.98`, per-token `logprob MAE 0.98` vs FP16 KV on V100 due to FP16 10-bit → BF16 7-bit mantissa rounding under SM70 `--dtype half`).*

*Bandwidth context: On 4× V100 (`3,193 GB/s` measured HBM2 read), Gemma 4 31B `p12` No-MTP (`51.83 tok/s`) achieves ~75% of `p12`'s own ~`68.7 tok/s` pure-read ceiling (1.5 B/weight). On MoE models (`Qwen3.5-35B-A3B`), `p12_moe` runs all 40 layers in `1.09 ms` (`M=1`) / `2.58 ms` (`M=4`, `585 GB/s`), and prefill runs at `3.53 ms/layer` (`3,627 tok/s` MoE-only).*

### `p12-KV` Shared-KV Multi-Query Cooperative FlashDecoding (V100 Single-Layer Decode)

For multi-token verification (`q_len > 1`, such as MTP3 or speculative decoding), `p12-KV` shares a single HBM KV read and shared-memory `p12` decode across up to 4 query tokens × all GQA heads inside one CTA (while preserving a dedicated `q_len == 1` fast path with zero regressions):

| TP4 Shape | Context | `q_len = 1` | `q_len = 4` (MTP3 / Spec Verify) | `q_len = 8` |
|---|---:|---:|---:|---:|
| **Qwen3.5-35B** (`D=256, Hq=4, Hkv=1`) | 98,304 | `0.423 ms` (**1.09×**) | `0.522 ms` (**3.21×** vs per-query) | `1.160 ms` (**2.93×**) |
| **Qwen3.8-27B** (`D=256, Hq=6, Hkv=1`) | 98,304 | `0.476 ms` (**1.09×**) | `0.927 ms` (**1.97×** vs per-query) | `1.784 ms` (**2.03×**) |
| **Gemma 4 26B** (`D=512, Hq=4, Hkv=1`) | 196,608 | `1.216 ms` (`1.216 ms/tok`) | `2.392 ms` (**2.03×** per-tok) | — |
| **Gemma 4 31B** (`D=512, Hq=8, Hkv=1`) | 98,304 | `0.615 ms` (**1.07×**) | `2.319 ms` (**1.06×**) | `4.413 ms` (**1.09×**) |

---

## Precision Scope (What Is and Isn't Bit-Exact)

- **Packed linear & MoE expert weights (all GPUs)**: Stored bit-for-bit in 12-bit `p12` Top-15 Exponent LUT planes + CSR escape tables (`-0.0` normalized to `+0.0`). Non-BF16 checkpoints and unsupported MoE activations (such as erf `gelu` or `None`; only `silu` and `gelu_pytorch_tanh` are fused) automatically step aside to upstream unquantized paths. Directly verified on GPU by `tests/test_p12_roundtrip.py` and `tests/test_p12_moe_roundtrip.py` (`pack_gpu()` / `pack_moe_gpu()` → CUDA `unpack_bf16_u16` / `p12_moe_unpack_bf16_u16` / `p12_moe_unpack_range_bf16`: **0 bit mismatches**, including sub-FP16-range `1e-20` and `1e8` outliers).
- **Decode path (`M <= 12` linear, `M <= 16` MoE, all GPUs)**: `decode_p12` reconstructs every packed BF16 weight bit identically into FP32 in registers and accumulates in FP32. Supports both FP16 (`--dtype half`) and native BF16 (`--dtype bfloat16`) I/O.
- **Prefill path (`M > 12` linear, `M > 16` MoE)**:
  - **SM80+ (`--dtype bfloat16`)**: Unpacks bit-exact BF16 weights (`unpack_bf16_u16` / `p12_moe_unpack_range_bf16`) directly into BF16 scratch for BF16 Tensor Core cuBLAS — **zero FP16 conversion on prefill as well**.
  - **SM70 / SM75 (`--dtype half`)**: Unpacks into FP16 scratch (≤ 24 MB for MoE via `p12_moe_unpack_range_h16` + `torch.bmm`) for FP16 Tensor Core cuBLAS (values outside FP16 normal/subnormal range flush to `0.0` or overflow to `±inf` via `__float2half`).
- **`p12-KV` cache (`YUZURI_1CAT_P12_KV=1`)**:
  - **Backend & mutual exclusion**: `p12-KV` hooks `TRITON_ATTN` (`VLLM_ATTENTION_BACKEND=TRITON_ATTN`) and is mutually exclusive with `cpu_overflow_kv` (`OVERFLOW_KV_GB > 0`). `serve.sh` enables `p12-KV` automatically on SM70/SM75 when `OVERFLOW_KV_GB=0`; on SM80+ `serve.sh` uses FlashAttention-2/3 by default, and users can opt into `p12-KV` via `P12_KV=1 ./serve.sh` (which selects `TRITON_ATTN`). If `OVERFLOW_KV_GB > 0`, both `serve.sh` and the runtime hook disable `p12-KV` automatically.
  - **SM80+ (`--dtype bfloat16`)**: Stores BF16 K/V activations bit-for-bit in 12-bit `p12` exponent+mantissa planes + per-block self-reclaiming CSR escape pool, and stages BF16 (`uint16_t`) in shared memory during decode without FP16 range clamping (0 quantization error against BF16 KV).
  - **SM70 / SM75 (`--dtype half`)**: Upstream K/V activations are FP16 (10-bit mantissa); the packer rounds them to BF16 (7-bit mantissa via round-to-nearest-even `f32_to_bf16_rn`), matching BF16 precision rather than preserving FP16's extra 3 mantissa bits.
  - **Per-block self-reclaiming escape pool, overflow clamping, CUDAGraph & MTP**: Each `(physical_block, kv_head)` owns a fixed escape slice (`YUZURI_1CAT_P12_KV_ESC_PER_BLOCK`, default `32` entries/block, >20× headroom over the measured 0.015% escape rate) whose cursor automatically resets whenever vLLM reuses a block (`slot % block_size == 0`) — eliminating monotonic saturation on long-running servers. If a single block's slice ever overflows, high-magnitude outliers (`e > base + 14`) clamp to the 15-exponent window boundary (preserving sign rather than zeroing to `0.0`), while incrementing `esc_drop[0]` and logging a warning to `stderr` (or raising `RuntimeError` if `YUZURI_1CAT_P12_KV_STRICT=1`). Under full CUDAGraph decode replay, `_choose_splits` is fixed at capture time and `_check_ring_overflow` runs on eager/prefill steps; under MTP speculative decoding, overwritten rejected draft slots on non-zero offsets hold their per-block escape entries until that block is reused.
- **Verification scope**: End-to-end serving benchmarks and all **`36/36`** CPU + CUDA GPU tests (`./setup.sh`) are verified on **SM70 (4× Tesla V100-SXM2-16GB)**, and all **`36/36`** CPU + CUDA GPU tests plus BF16 GEMV & 4D `p12-KV` kernel benchmarks are verified on **SM120 (RTX 5070 Ti Blackwell, CUDA 13.1)**. GitHub Actions CI runs the `18` CPU/format-reference & upstream-seam tests (verifying 0 bit mismatches for `p12` linear, `p12` MoE, and `p12-KV` reference roundtrips, plus upstream vLLM `main` 4D KV & `kv_cache_planning` hooks) and compiles all 4 CUDA kernels across **`sm_70`, `sm_75`, `sm_80`, `sm_89`, `sm_90`, and `sm_120`** (`compile-cuda-multiarch`).
- **Non-packed tensors & activations**: Follow `--dtype` (`bfloat16` on SM80+, `half` on SM70/SM75).

---

## Architecture & Runtime Hooks

Core `p12` linear, MoE, and KV hooks are model-agnostic across unmodified HF BF16 Dense/MoE/Hybrid checkpoints (with optional architecture-specific fused kernels such as `gemma4_qkv_norm_rope` for Gemma 4). All CUDA kernels use portable standard CUDA primitives (compile-verified across **`sm_70`–`sm_120`**) and attach via seam-checked runtime hooks (`python/yuzuri_1cat/_seam.py`) that verify upstream signatures and step aside automatically if the serving engine already provides the feature:

1. **`p12_linear` + `csrc/p12_v2.cu`** — Hooks `UnquantizedLinearMethod` (any Dense / Hybrid / MoE linear layer), `ParallelLMHead` (128-bit `uint4` FP16 GEMV at `890 GB/s`), and standard SwiGLU/GeGLU MLPs (`LlamaMLP`, `Qwen2MLP`, `Qwen3MLP`, `Qwen2MoeMLP`, `Gemma4MLP`, plus optional `gemma4_qkv_norm_rope`). Auto-dispatches FP16 (`h16`) or native BF16 (`bf16`) kernels based on activation dtype.
2. **`p12_moe` + `csrc/p12_moe.cu`** — Hooks `UnquantizedFusedMoEMethod` for any gated MoE (`is_act_and_mul=True`, `has_bias=False`, `H, N % 16 == 0`). Supports both **3D fused** (Gemma 4, Qwen3.5) and **2D per-expert** (Qwen MTP, Mixtral) checkpoints with lazy per-layer CPU allocation and immediate GPU packing. Auto-dispatches FP16 or native BF16 decode (`p12_moe_fwd_{h16,bf16}`) and chunked `bmm` prefill (`p12_moe_unpack_range_{h16,bf16}`).
3. **`p12_kv` + `csrc/p12_kv.cu`** — 12-bit BF16-precision KV cache (`YUZURI_1CAT_P12_KV=1`, inline 16-byte-aligned per-vector layout inside `TRITON_ATTN`, saving 18.8–23.4% KV VRAM; bit-exact for BF16 KV on SM80+, BF16 7-bit mantissa on SM70 `--dtype half`) + zero-sync GPU packer + Shared-KV Multi-Query cooperative shared-memory FlashDecoding (~2.0–2.2× faster long-context decode vs FP16 KV on V100, and up to 3.21× faster `q_len > 1` multi-query verification).
4. **`sm70_fp8_decode` + `csrc/sm70_fp8_decode.cu`** — Native FlashDecoding CUDA kernel for `TRITON_ATTN` (`float16` & `fp8_e5m2`, multi-query `q_len <= 8`, dynamic SM-count split-K scaling). Enabled automatically on SM70/SM75; disabled on SM80+ where FlashAttention-2/3 runs natively.
5. **`triton_gemm_prefill` & `triton_decode_segments`** — Blocked cuBLAS FP16 GEMM prefill and split-K scaling for SM70/SM75 `TRITON_ATTN`.
6. **`cpu_overflow_kv` & `hybrid_kv_page_scale`** — O(1) GPU-first 2-tier pinned-RAM KV overflow and power-of-2 hybrid KV block scaling (works on all GPUs).

---

## Requirements

- **GPUs**: Any NVIDIA GPU (`sm_70` Volta, `sm_75` Turing, `sm_80`/`sm_86` Ampere, `sm_89` Ada, `sm_90` Hopper, `sm_120` Blackwell). `setup.sh` auto-detects `CUDA_ARCH`.
- **Runtime**: [1Cat-vLLM 1.5.4](https://github.com/1CatAI/1Cat-vLLM) (runtime-verified) and **upstream vLLM `main`** (dual-compatible hooks for `unquantized_fused_moe_method`, 4D packed `p12-KV` via `TritonAttentionBackend.customize_spec`, and `kv_cache_planning`, verified by unit & 4D CUDA layout tests) + CUDA Toolkit (`nvcc`).
- **Model**: Any unmodified Hugging Face BF16 `safetensors` checkpoint.

## Quickstart

```bash
git clone https://github.com/05yuki/LLM-Fold12.git
cd LLM-Fold12

# 1. Build all 4 CUDA libraries for your GPU arch and run all CPU + GPU bit-exact tests
./setup.sh

# 2. Serve ANY BF16 model (auto-detects GPU arch, dtype, Attention backend, MoE/VL/Hybrid, GPU count)
MODEL=/path/to/Qwen3.5-35B-A3B CTX=114688 CHUNK=512 ./serve.sh
MODEL=/path/to/gemma-4-26B-A4B-it CTX=131072 ./serve.sh
MODEL=/path/to/gemma-4-31B-it KVD=fp8_e5m2 CTX=262144 OVERFLOW_KV_GB=1.0 ./serve.sh
MODEL=/path/to/Qwen3.8-27B MTP=3 KVD=float16 CTX=262144 OVERFLOW_KV_GB=2.2 ./serve.sh

# 3. Verify cold prefill (cached_tokens == 0), decode speed, and needle recall
python3 tools/bench.py --url http://127.0.0.1:8000 --model <served-name> --lengths 12K,40K,85K
```

## Related Work & Inspiration

- **ZipServ** (Fan et al., ASPLOS '26, [`arXiv:2603.17435`](https://arxiv.org/abs/2603.17435)) — *Fast and Memory-Efficient LLM Inference with Hardware-Aware Lossless Compression*. Direct inspiration for replacing variable-length entropy coding with fixed-width exponent codes + outlier separation and fusing on-the-fly register decompression into the matrix-multiply kernel. While ZipServ uses 3-bit fixed-width exponent codes (7 exponents), `p12` widens this to a 4-bit **Top-15 Exponent LUT** (`uint8 exp_lut[16]`, 15 most-frequent non-zero exponents + CSR escape/zero code `15`) because measured BF16 checkpoints such as Gemma 4 31B cover 96.7–97.5% in 7 exponents vs. **99.97–99.98%** in 15 exponents (~0.01–0.03% escapes), and a non-contiguous LUT absorbs bimodal weight distributions (such as dead rows at BF16 `exp=3` in Qwen3.5-35B-A3B) in a single LUT slot while preserving 128-bit coalesced loads (`sm` + `ex`).
- **DFloat11** (Zhang et al., 2025, [`arXiv:2504.11651`](https://arxiv.org/abs/2504.11651)) & **ZipNN** (Hershcovitch et al., 2024, [`arXiv:2411.05239`](https://arxiv.org/abs/2411.05239)) — Foundational work showing that trained BF16 weight exponents have ~2.6 bits of entropy and can be losslessly separated from sign+mantissa bytes (via Huffman / byte-grouping).
- **Cloudflare Unweight** (`Cf-TR-2026.04`) — Verbatim escape handling for rare exponent values.

## License

Apache-2.0 — see [LICENSE](LICENSE).
