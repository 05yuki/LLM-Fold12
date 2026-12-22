![LLM-Fold12 — Lossless 12-Bit BF16 Packing for CUDA, Vulkan & Metal](docs/llm-fold12-cover.jpg)

# LLM-Fold12

LLM-Fold12 is an engine-agnostic lossless 12-bit BF16 (`p12`) weight format, kernel suite, and transparent MOD for PyTorch, CUDA, Vulkan, and Metal.
Models stay unmodified BF16 checkpoints while eligible weights are packed on the fly to 12 bits per weight (~25% smaller memory footprint, zero offline conversion, zero calibration).

Packing preserves every finite BF16 weight value bit-exactly and normalizes `-0.0` to `+0.0`. [KV cache precision](#precision-and-limits) depends on the input dtype and available escape space.

[Backends](#backends-and-integrations) · [Quick start](#quick-start) · [Compatibility](docs/runtime.md) · [Benchmarks](docs/benchmarks.md) · [Accuracy](docs/accuracy.md) · [Format](FORMAT.md)

## Backends and integrations

| Backend / Target | Hardware | Integration | What it provides |
|---|---|---|---|
| **PyTorch / Hugging Face** | CUDA, Apple MPS, CPU | [`llm_fold12.fold_model()`](python/llm_fold12/mod.py) · [`examples/transformers_p12.py`](examples/transformers_p12.py) | Transparent BF16 `nn.Linear` -> `P12Linear` drop-in MOD (auto-uses `libp12_v2.so` on CUDA) |
| **vLLM** | NVIDIA SM70–SM120 | Built-in plugin (`LLM_FOLD12=1`) · [`serve.sh`](serve.sh) | On-the-fly weight packing, MoE, optional `p12-KV` |
| **SGLang (Yuzuri)** | NVIDIA SM120 / Dual-EPYC | [05yuki/yuzuri](https://github.com/05yuki/yuzuri) | Links `csrc/p12_v2.cu`, `csrc/p12_moe.cu`, `csrc/p12_lora.cu` |
| **1CatRT** | NVIDIA SM70 (4× V100) | [05yuki/LLM-Fold12-1CatRT](https://github.com/05yuki/LLM-Fold12-1CatRT) | Dedicated 1CatRT MOD (native SM70 HMMA884 + MoE, 1M CPU KV, 10-config benchmark suite) |
| **Vulkan & Metal** | Apple Silicon, Vulkan GPUs, Lavapipe CPU | [`vulkan/p12_vulkan.py`](vulkan/p12_vulkan.py) | Standalone WGSL GEMV and batched GEMM kernels via `wgpu` |
| **Formal Proofs** | Host (AnTT / Rattle) | [`proofs/`](proofs) | Machine-checked bit-exact `p12` pack/unpack and paged attention proofs |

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

- **4× Tesla V100-SXM2 (16 GB each) — 1CatRT (7 models / 10 configs, up to 1M CPU KV)**: see [05yuki/LLM-Fold12-1CatRT](https://github.com/05yuki/LLM-Fold12-1CatRT#results--four-tesla-v100-sxm2-gpus-16-gb-each).
- **Vulkan & Metal (Apple M6, RTX 5070 Ti) & kernel timings**: see [docs/benchmarks.md](docs/benchmarks.md).

## Vulkan and Metal

[Standalone WGSL kernels](vulkan/p12_vulkan.py) run through `wgpu` on Vulkan and Metal.
They unpack BF16 weights and compute GEMV and batched GEMM directly from `p12`.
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

Setup builds the CUDA libraries (`p12_v2`, `p12_moe`, `p12_kv`, `p12_lora`, and QSA/overflow helpers) and runs the test suite.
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
