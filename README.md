![LLM-Fold12 — Lossless 12-Bit BF16 Packing for CUDA, Vulkan & Metal](docs/llm-fold12-cover.jpg)

# LLM-Fold12

LLM-Fold12 is an engine-agnostic lossless 12-bit BF16 (`p12`) weight format, kernel suite, and transparent MOD for PyTorch, CUDA, Vulkan, and Metal.
Models stay unmodified BF16 checkpoints while eligible weights are packed on the fly to 12 bits per weight (~25% smaller memory footprint, zero offline conversion, zero calibration).

Packing preserves every finite BF16 weight value bit-exactly and normalizes `-0.0` to `+0.0`. [KV cache precision](#precision-and-limits) depends on the input dtype and available escape space.

[Backends](#backends-and-integrations) · [1CatRT MOD](https://github.com/05yuki/LLM-Fold12-1CatRT) · [Quick start](#quick-start) · [Compatibility](docs/runtime.md) · [Benchmarks](docs/benchmarks.md) · [Accuracy](docs/accuracy.md) · [Format](FORMAT.md)

> [!NOTE]
> Looking for the **1CatRT integration** (4× Tesla V100-SXM2 16 GB, native SM70 HMMA884 + MoE, 1M host-mapped CPU KV, 7 models / 10 configs)?
> It lives in the companion repository **[05yuki/LLM-Fold12-1CatRT](https://github.com/05yuki/LLM-Fold12-1CatRT)** (same core/extension split as `yuzuri` / `yuzuri-deepseek-v4.1-flash-1017`).

## Backends and integrations

| Backend / Target | Hardware | Integration | What it provides |
|---|---|---|---|
| **PyTorch / Hugging Face** | CUDA, Apple MPS, CPU (AVX2+OMP) | [`llm_fold12.fold_model()`](python/llm_fold12/mod.py) · [`mps_kernels.py`](python/llm_fold12/mps_kernels.py) · [`csrc/p12_cpu.c`](csrc/p12_cpu.c) | Transparent BF16 `nn.Linear` -> `P12Linear` drop-in MOD (native CUDA `libp12_v2.so`, native Metal via `torch.mps.compile_shader`, `libp12_cpu.so` 49.7× AVX2+OMP on CPU) |
| **vLLM** | NVIDIA SM70–SM120 | Built-in plugin (`LLM_FOLD12=1`) · [`serve.sh`](serve.sh) | On-the-fly weight packing, MoE, optional `p12-KV` |
| **SGLang (Yuzuri)** | NVIDIA SM120 / Dual-EPYC | [05yuki/yuzuri](https://github.com/05yuki/yuzuri) | Links `csrc/p12_v2.cu`, `csrc/p12_moe.cu`, `csrc/p12_lora.cu` |
| **1CatRT** | NVIDIA SM70 (4× V100) | [05yuki/LLM-Fold12-1CatRT](https://github.com/05yuki/LLM-Fold12-1CatRT) | Dedicated 1CatRT MOD (native SM70 HMMA884 + MoE, 1M CPU KV, 10-config benchmark suite) |
| **Vulkan & Metal** | Apple Silicon, Vulkan GPUs, Lavapipe CPU | [`vulkan/p12_vulkan.py`](vulkan/p12_vulkan.py) | Standalone WGSL GEMV and batched GEMM kernels via `wgpu` |
| **Formal Proofs & Rattle** | Host (AnTT / Rattle) | [`proofs/`](proofs) · [`rattle_p12/`](rattle_p12) | Machine-checked bit-exact `p12` pack/unpack and paged attention proofs (20 proved theorems + 30 definitions/types checked by AnTT; proofs cover the mathematical model and core 6 Rattle helpers, not the AVX2/CUDA kernels) |

## Transparent PyTorch MOD (any Hugging Face BF16 model)

Your model code continues to treat weights as standard BF16 while `llm_fold12.fold_model(model)` transparently replaces eligible `nn.Linear` layers with lossless 12-bit `P12Linear`:

```python
import torch
from transformers import AutoModelForCausalLM
import llm_fold12

model = AutoModelForCausalLM.from_pretrained("...", dtype=torch.bfloat16).cuda().eval()
summary = llm_fold12.fold_model(model, exclude=("lm_head",))
print(f"folded={summary.folded}, ratio={summary.compression_ratio:.3f}")
```

See [`examples/transformers_p12.py`](examples/transformers_p12.py) for a complete runnable script.

## Results

### One RTX 5070 Ti (16 GB) — vLLM

Upstream vLLM 0.34.0 ran in eager mode with BF16 activations.
FA denotes FlashAttention. The last row uses Triton attention with packed KV.

| Model | BF16 (GiB) | Packed (GiB) | KV pool | Decode | Prefill (12K) |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 18.00 | 13.51 | 28.7K | 45.92 | 3,954 |
| Gemma 4 E4B (FA) | 14.92 | 12.59 | 37.7K | 20.46 | 5,445 |
| Gemma 4 E4B (p12-KV) | 14.92 | 12.59 | 44.0K | 22.44 | 3,662 |

### Transparent PyTorch MOD (Four Tesla V100-SXM2 GPUs)

End-to-end verification on unmodified BF16 Hugging Face checkpoints using native `libp12_cpu.so` pack + `libp12_v2.so` CUDA `gemv_p12_bf16` / `unpack_bf16_u16` (via [`examples/verify_v100_e2e.py`](examples/verify_v100_e2e.py), no `accelerate` required):

| Model | Mode | Total VRAM (4× V100) | Folded Linear Weights | E2E Decode (`generate`) | Logits Max Diff |
|---|---|---:|---:|---:|---:|
| Muse-Glimmer-1.5-30B (52L dense) | BF16 baseline | 51.97 GiB | 50.33 GB | 10.67 tok/s | — |
| **Muse-Glimmer-1.5-30B (52L dense)** | **p12 MOD** | **40.33 GiB (-11.64 GiB)** | **37.80 GB (75.11%)** | **11.76 tok/s (+10.2%)** | **0.0** |
| Huihui-Qwen3.8-27B (64L hybrid) | BF16 baseline | 50.10 GiB | 48.70 GB | 8.94 tok/s | — |
| **Huihui-Qwen3.8-27B (64L hybrid)** | **p12 MOD** | **38.85 GiB (-11.25 GiB)** | **36.58 GB (75.10%)** | 8.29 tok/s (32/32 exact) | **0.0** |

Single-layer `M=1` decode GEMV through `P12Linear` on one Tesla V100-SXM2 (900 GB/s HBM2):

| Shape (`N×K`, `M=1`) | BF16 `F.linear` | `P12Linear` (`gemv_p12_bf16`) | Effective HBM2 | Speedup |
|---|---:|---:|---:|---:|
| `5120×5120` | 70.7 us | **50.5 us** | 780 GB/s | **1.40×** |
| `17408×5120` | 221.6 us | **156.5 us** | **853 GB/s** | **1.42×** |
| `5120×17408` | 229.9 us | **162.5 us** | 819 GB/s | **1.41×** |

### Transparent PyTorch MOD (Apple M6 — Native Metal via `torch.mps.compile_shader`)

Zero external dependencies beyond PyTorch on macOS MPS (`Qwen/Qwen2.5-1.5B-Instruct`, 196 folded `nn.Linear` layers, packed on CPU via `libp12_cpu.so` in `2.11s`):

| Mode | MPS Allocated Memory | E2E Decode (64 tok) | Single-Layer `8960×1536` (`M=1`) | Logits Max Diff |
|---|---:|---:|---:|---:|
| BF16 baseline | 2.899 GiB | 38.91 tok/s | 215.8 us | — |
| **p12 MOD (Metal)** | **2.290 GiB (-0.609 GiB)** | **44.24 tok/s (1.14×)** | **168.0 us (1.28×)** | **0.0** |

### 1CatRT (Four Tesla V100-SXM2 GPUs)

For the dedicated 1CatRT MOD (`apply.sh`, SM70 HMMA884 + MoE, 1M host-mapped CPU KV, Gemma 4 SWA Ring KV) and full 7-model / 10-config benchmark tables (`NemoChonk-95B`, `Muse-Glimmer-30B`, `Qwen4-35B`, `Qwen3.8-27B`, `Qwen3.5-35B`, `Gemma 4 31B/26B`), see **[05yuki/LLM-Fold12-1CatRT](https://github.com/05yuki/LLM-Fold12-1CatRT)**.

### CPU Pack / Unpack (`libp12_cpu.so` & Rattle `libp12_rattle.so`)

Measured on a `4096×4096` BF16 weight matrix (`33.6 MB`, bit-exact parity across all 65,536 BF16 bit patterns including `-0.0` normalization and CSR escapes):

| Operation | Pure PyTorch | `libp12_rattle.so` (Rattle `-c opt`, 1T) | `libp12_cpu.so` (AVX2+OMP) | Speedup (AVX2+OMP) |
|---|---:|---:|---:|---:|
| `pack_bf16` | 296.59 ms | 120.69 ms (`2.5×`) | **5.96 ms** (`5.63 GB/s`) | **49.7×** |
| `unpack_bf16` | 195.19 ms | 61.78 ms (`3.2×`) | **8.07 ms** (`4.16 GB/s`) | **24.2×** |

Set `LLM_FOLD12_USE_RATTLE=1` (with `LLM_FOLD12_LIB_DIR` pointing to `rattle_p12/bazel-bin`) to run `llm_fold12.fold_model()` on the Rattle-compiled shared library `libp12_rattle.so` (the 6 core bit-packing helpers in `rattle_p12/src/lib.rt` are formally proved in AnTT; the C-ABI pointer/CSR FFI wrapper in `rattle_p12/ffi/lib.rt` is compiled with `proved = False`).

- **Vulkan & Metal (Apple M6, RTX 5070 Ti) & kernel timings**: see [docs/benchmarks.md](docs/benchmarks.md).

## Vulkan and Metal

[Standalone WGSL kernels](vulkan/p12_vulkan.py) run through `wgpu` on Vulkan and Metal.
They unpack BF16 weights and compute GEMV and batched GEMM directly from `p12`.
Verified end-to-end on both **Apple M6 (Metal)** (`8192×4096` GEMV `1.24×`, `161.5 GB/s` eff) and **Tesla V100-SXM2 (Vulkan, zero CUDA)** (`Qwen/Qwen2.5-1.5B-Instruct`, 196 folded layers `2.62 -> 1.97 GB`, `0-bit` unpack diff, `16/16` greedy token match).
The vLLM serving plugin and KV cache still require CUDA.

```bash
python -m pip install numpy wgpu==0.33.0
python -m unittest discover -s tests -p test_p12_vulkan.py -v
```

The CPU test uses Mesa Lavapipe. Set `FOLD12_REQUIRE_LAVAPIPE=1` to require a Vulkan CPU adapter.
Set `FOLD12_GPU_BENCH=1` to include the correctness checks and benchmark on a Vulkan or Metal GPU.

## Quick start

For CUDA kernels and vLLM serving, start in a Python 3.10+ environment with CUDA-enabled PyTorch.
You also need an NVIDIA GPU, `nvidia-smi`, a CUDA toolkit with `nvcc` and a host compiler with OpenMP support.

### Build

```bash
git clone https://github.com/05yuki/LLM-Fold12.git
cd LLM-Fold12
./setup.sh
```

Setup builds the native CPU library (`libp12_cpu.so`) and CUDA libraries (`p12_v2`, `p12_moe`, `p12_kv`, `p12_ple`, and QSA/overflow helpers), then runs the test suite.
It skips GPU tests if PyTorch cannot access CUDA.
Set `CUDA_HOME` to select a toolkit or `CUDA_ARCH` to override detection of the first GPU.
`csrc/p12_lora.cu` also provides standalone bit-exact BF16 LoRA shrink and expand-add CUDA kernels (`p12_lora_shrink_bf16`, `p12_lora_expand_add_bf16` with coalesced `B^T` layout, per-token `weight_indices`, static CUDA-graph-safe CSR escapes, and SM120 PDL), used by downstream engines such as [Yuzuri](https://github.com/05yuki/yuzuri) (`KT_P12_LORA=1`).

### Serve one model (vLLM)

This example targets one RTX 5070 Ti with upstream vLLM.
Replace the path with a local BF16 checkpoint directory containing `config.json`.

```bash
MODEL=/path/to/Qwen3.5-9B TP=1 CTX=16384 EXTRA=--enforce-eager ./serve.sh
```

Direct `vllm serve` launches require `LLM_FOLD12=1` or `YUZURI_1CAT=1` to enable hooks. See [plugin installation and model examples](docs/runtime.md#install-the-plugin).

### Verify in another terminal

```bash
curl -fsS http://127.0.0.1:8000/v1/models
python3 tools/bench.py --url http://127.0.0.1:8000 --chat --runs 2 --lengths 12K
```

## How packing works

| Representation | Sign | Exponent | Fraction | Main data |
|---|---:|---:|---:|---:|
| BF16 | 1 bit | 8 bits | 7 bits | 16 bits |
| p12 | 1 bit | 4-bit code | 7 bits | 12 bits |

For each tensor or expert, 15 codes select common exponents from a lookup table.
The last code marks zero or an uncommon value stored in a sparse escape table.
The sign and fraction stay intact. The [format specification](FORMAT.md) describes both tables and their storage costs.

## Precision and limits

- **Weights.** Linear and MoE packing maps `-0.0` to `+0.0`. Restoring the weights does not guarantee identical logits across activation types or accumulation orders.
- **GPU KV.** Optional `p12-KV` uses `TRITON_ATTN`. BF16 values round-trip within the escape budget, subject to zero normalization. FP16 inputs round to BF16 first. Overflow can change values.
- **Host KV.** CPU overflow uses a separate packing path. The launcher disables GPU `p12-KV` when `OVERFLOW_KV_GB` is positive.

See [precision and overflow handling](docs/precision.md) and [numerical and retrieval checks](docs/accuracy.md). [Yuzuri](https://github.com/05yuki/yuzuri/blob/main/docs/details.md#lossless-12-bit-bf16-p12) links `LLM-Fold12`'s `csrc/p12_v2.cu`, `csrc/p12_moe.cu`, and `csrc/p12_lora.cu` alongside its own KT hot-lend and `P12B` CPU arena kernels (`p12_hot_arena.cu`).

## Related work

- [ZipServ](https://arxiv.org/abs/2603.17435) combines fixed-width exponent codes with outlier handling in GEMV.
- [DFloat11](https://arxiv.org/abs/2504.11651) and [ZipNN](https://arxiv.org/abs/2411.05239) separate BF16 exponents from other bits for compression.
- Cloudflare Unweight (`Cf-TR-2026.04`) stores rare exponents as explicit exceptions.
- [vLLM RFC #63626](https://github.com/vllm-project/vllm/issues/63626) discusses a 12-bit dense weight layout and a Triton decode kernel.

## License

Apache-2.0 — see [LICENSE](LICENSE).
