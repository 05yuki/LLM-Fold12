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
| NemoChonk-Nano-95B-A7B-Preview | 13.82 | 125.6K | MTP3 | 150.5 | 7,631 (4K) / 8,557 (16K) / 10,467 (64K) | 169.7 (16K) |
| NemoChonk-Nano-95B-A7B-Preview (1M CPU KV) | 13.82 | 1,048.6K | MTP3 | 145.7 | 8,421 (16K) / 8,417 (64K) / 8,062 (128K) | 166.2 (16K) / 149.4 (64K) / 151.2 (128K) |
| Muse-Glimmer-1.5-30B | 10.88 | 312.8K | DFlash2-7 | 147.8 | 3,896 (4K) / 3,567 (16K) / 2,982 (64K) | 89.3 (64K) |
| Muse-Glimmer-1.5-30B (1M CPU KV) | 10.88 | 1,048.6K | DFlash2-7 | 90.6 | 3,601 (16K) / 2,914 (64K) / 2,315 (128K) | 85.0 (64K) / 65.0 (128K) |
| Qwen4-35B-A3B | 13.44 | 96.0K | MTP4 | 205.6 | 7,257 (4K) / 8,217 (16K) | 201.4 (16K) |
| Qwen4-35B-A3B (1M CPU KV) | 13.44 | 1,048.6K | MTP4 | 216.8 | 8,044 (16K) / 1,845 (64K) / 923 (128K) | 211.1 (16K) / 157.0 (64K) / 101.6 (128K) |
| Qwen3.8-27B | 10.67 | 316.9K | MTP4 | 121.8 | 3,839 (4K) / 3,912 (16K) / 3,428 (64K) | 115.1 (64K) |
| Qwen3.5-35B-A3B | 12.93 | 336.6K | MTP | 463.6 | 8,675 (4K) / 8,149 (16K) / 5,699 (64K) | 418.0 (64K) |
| Gemma 4 31B-it | 11.00 | 178.4K | Q-only MTP4 | 104.6 | 3,019 (4K) / 3,029 (16K) / 2,516 (64K) | 61.0 (16K) / 41.3 (64K) |
| Gemma 4 26B-A4B-it | 9.68 | 749.0K | Q-only MTP4 | 253.4 | 8,956 (4K) / 9,061 (16K) / 7,929 (64K) | 161.7 (16K) / 109.7 (64K) |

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
