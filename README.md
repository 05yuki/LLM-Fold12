![LLM-Fold12 — Lossless 12-Bit BF16 Packing for CUDA, Vulkan & Metal](docs/llm-fold12-cover.jpg)

# LLM-Fold12

LLM-Fold12 packs BF16 weights on the fly as [1CatRT](https://github.com/1CatAI/1CatRT) or vLLM loads a Hugging Face `safetensors` checkpoint.
On a 16 GB RTX 5070 Ti, Qwen3.5-9B uses 13.51 GiB for weights that occupy 18.00 GiB in BF16.

The packed data uses 12 bits per weight plus lookup and escape tables.
Eligible weights typically take about 25% less memory. No offline conversion or calibration is required.
Packing preserves finite BF16 weight values and normalizes signed zero. [KV cache precision](#precision-and-limits) depends on the input dtype and available escape space.

[Quick start](#quick-start) · [Compatibility](docs/runtime.md) · [Benchmarks](docs/benchmarks.md) · [Accuracy](docs/accuracy.md) · [Format](FORMAT.md)

## Results

Throughput is in tokens/s. Decode rates are short-prompt throughput after the first token.
Packed sizes cover weights only. Pool sizes count tokens and may exceed the configured context limit.

### Four Tesla V100-SXM2 GPUs (16 GB each) — 1CatRT

Apply [`1catrt_mod/apply.sh`](1catrt_mod/apply.sh) to [1CatRT](https://github.com/1CatAI/1CatRT) and launch with `BACKEND=1catrt MODEL=/path/to/model ./serve.sh` (auto-planned via [`tools/plan_1catrt.py`](tools/plan_1catrt.py), zero manual overrides; set `CPU_KV_TOKENS=1048576` for 1M host-mapped CPU KV overflow).
All seven models below run 100% lossless BF16 -> p12 (native SM70 dense + MoE WMMA prefill, host-mapped PLE, SWA Ring KV + Q-only MTP4 on Gemma 4, and text-only vision skip).

| Model | Packed (GiB/GPU) | KV pool | Speculative | Decode | Prefill | Long decode |
|---|---:|---:|---|---:|---|---|
| NemoChonk-Nano-95B-A7B-Preview | 13.82 | 125.6K | MTP3 | 148.8 | 7,590 (4K) / 8,335 (16K) / 10,007 (64K) | 148.2 (16K) |
| NemoChonk-Nano-95B-A7B-Preview (1M CPU KV) | 13.82 | 1,048.6K | MTP3 | 132.4 | 8,204 (16K) / 8,221 (64K) / 7,910 (128K) | 156.5 (16K) / 147.7 (64K) / 154.7 (128K) |
| Muse-Glimmer-1.5-30B | 10.88 | 399.1K | DFlash2-7 | 115.5 | 3,599 (4K) / 3,081 (16K) / 2,670 (64K) | 99.3 (64K) |
| Muse-Glimmer-1.5-30B (1M CPU KV) | 10.88 | 1,048.6K | DFlash2-7 | 79.7 | 2,905 (16K) / 2,096 (64K) / 1,276 (128K) | 83.6 (64K) / 77.6 (128K) |
| Qwen4-35B-A3B | 13.44 | 96.0K | MTP4 | 193.6 | 7,111 (4K) / 8,102 (16K) | 168.6 (16K) |
| Qwen4-35B-A3B (1M CPU KV) | 13.44 | 1,048.6K | MTP4 | 212.2 | 8,064 (16K) / 1,854 (64K) / 918 (128K) | 187.7 (16K) / 165.5 (64K) / 115.7 (128K) |
| Qwen3.8-27B | 10.67 | 455.2K | MTP4 | 124.1 | 3,418 (4K) / 3,461 (16K) / 3,064 (64K) | 105.7 (64K) |
| Qwen3.5-35B-A3B | 12.93 | 336.6K | MTP | 478.0 | 8,565 (4K) / 8,127 (16K) / 5,684 (64K) | 425.7 (64K) |
| Gemma 4 31B-it | 11.00 | 271.3K | Q-only MTP4 | 96.9 | 3,050 (4K) / 2,524 (16K) / 2,122 (64K) | 69.6 (16K) / 33.7 (64K) |
| Gemma 4 26B-A4B-it | 9.68 | 849.0K | Q-only MTP4 | 257.1 | 8,683 (4K) / 8,811 (16K) / 7,610 (64K) | 151.6 (16K) / 108.5 (64K) |

### One RTX 5070 Ti (16 GB) — vLLM

Upstream vLLM 0.34.0 ran in eager mode with BF16 activations.
FA denotes FlashAttention. The last row uses Triton attention with packed KV.

| Model | BF16 (GiB) | Packed (GiB) | KV pool | Decode | Prefill (12K) |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 18.00 | 13.51 | 28.7K | 45.92 | 3,954 |
| Gemma 4 E4B (FA) | 14.92 | 12.59 | 37.7K | 20.46 | 5,445 |
| Gemma 4 E4B (p12-KV) | 14.92 | 12.59 | 44.0K | 22.44 | 3,662 |

See [long prompts, baselines and kernel timings](docs/benchmarks.md) for the individual measurements.

## Vulkan and Metal

[Standalone WGSL kernels](vulkan/p12_vulkan.py) run through wgpu on Vulkan and Metal.
They unpack BF16 weights and compute GEMV and batched GEMM directly from p12.
The vLLM serving plugin and KV cache still require CUDA.

See [kernel measurements](docs/benchmarks.md#vulkan-and-metal) for Apple M6 and RTX 5070 Ti results.
To test from a source checkout, install the optional dependencies and run the suite.

```bash
python -m pip install numpy wgpu==0.33.0
python -m unittest discover -s tests -p test_p12_vulkan.py -v
```

The CPU test uses Mesa Lavapipe. Set `FOLD12_REQUIRE_LAVAPIPE=1` to require a Vulkan CPU adapter.
Set `FOLD12_GPU_BENCH=1` to include the correctness checks and benchmark on a Vulkan or Metal GPU.
Check the test log for skipped adapters.

## Quick start

For CUDA serving, start in a Python 3.10+ environment with CUDA-enabled PyTorch and a [compatible serving engine](docs/runtime.md).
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
`csrc/p12_lora.cu` also provides standalone bit-exact BF16 LoRA shrink and expand-add CUDA kernels (`p12_lora_shrink_bf16`, `p12_lora_expand_add_bf16` with coalesced `B^T` layout, per-token `weight_indices`, static CUDA-graph-safe CSR escapes, and SM120 PDL), used by downstream engines such as Yuzuri (`KT_P12_LORA=1`).

### Serve one model

This example targets one RTX 5070 Ti with upstream vLLM.
Replace the path with a local BF16 checkpoint directory containing `config.json`.
Run the command from the checkout and leave the server running.

```bash
MODEL=/path/to/Qwen3.5-9B TP=1 CTX=16384 EXTRA=--enforce-eager ./serve.sh
```

The launcher works directly from the checkout.
Direct `vllm serve` launches now require `LLM_FOLD12=1` or `YUZURI_1CAT=1` to enable hooks. See [plugin installation and model examples](docs/runtime.md#install-the-plugin).

### Verify in another terminal

From the same checkout and Python environment, wait for the server to become ready, then run:

```bash
curl -fsS http://127.0.0.1:8000/v1/models
python3 tools/bench.py --url http://127.0.0.1:8000 --chat --runs 2 --lengths 12K
```

Check that the long prompt reports `cached=0` and `needle=PASS`.
Leave room for the chat template and generated tokens when choosing [longer tests](docs/benchmarks.md#reproduce-the-measurements).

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

See [precision and overflow handling](docs/precision.md) and [numerical and retrieval checks](docs/accuracy.md). [Yuzuri](https://github.com/05yuki/yuzuri/blob/main/docs/details.md#lossless-12-bit-bf16-p12) links `LLM-Fold12`'s `csrc/p12_v2.cu`, `csrc/p12_moe.cu`, and `csrc/p12_lora.cu` alongside its own KT hot-lend and `P12B` CPU arena kernels (`p12_hot_arena.cu`); note that the contiguous-window and `P12B` layouts are distinct from `LLM-Fold12`'s Top-15 LUT format.

## Related work

- [ZipServ](https://arxiv.org/abs/2603.17435) combines fixed-width exponent codes with outlier handling in GEMV.
- [DFloat11](https://arxiv.org/abs/2504.11651) and [ZipNN](https://arxiv.org/abs/2411.05239) separate BF16 exponents from other bits for compression.
- Cloudflare Unweight (`Cf-TR-2026.04`) stores rare exponents as explicit exceptions.
- [vLLM RFC #63626](https://github.com/vllm-project/vllm/issues/63626) discusses a 12-bit dense weight layout and a Triton decode kernel.

## License

Apache-2.0 — see [LICENSE](LICENSE).
