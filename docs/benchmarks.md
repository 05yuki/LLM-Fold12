# Serving benchmarks

[Summary tables](../README.md#results) report packed weights per GPU and total KV capacity.
The prompt lengths below are measured lengths, rounded for display.
The V100 runs used 1Cat-vLLM `f3a1e1f5` with `MEM_GUARD=1` on December 8, 2026.
The launcher derived utilization, chunk size and CPU overflow from the launch plan.
The single RTX 5070 Ti ran upstream vLLM 0.34.0 with the installed plugin, `--dtype bfloat16` and `--enforce-eager`.
Instruction-tuned models used chat requests.

## Long prompts

Prefill and decode are in tokens/s. Prefill divides prompt tokens by time to first token.
Decode divides completion tokens after the first by elapsed time after the first token.
The reported rates are two-run medians. The last two columns retain individual second-run readings where recorded.
Each row passed the needle check. See [retrieval checks](accuracy.md#long-context-retrieval) for separate multi-key tests.

### Four V100 GPUs

| Model | Prompt | Prefill | Decode | Run 2 prefill | Run 2 decode |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B (48K) | 21.0K | 5,184 | 245.0 | 5,972 | 252.8 |
| Qwen4-35B-A3B (48K) | 26.5K | 4,944 | 242.4 | 5,661 | — |
| Qwen4-35B-A3B (512K) | 19.7K | 5,481 | 258.2 | 6,427 | — |
| Qwen4-35B-A3B (512K) | 97.5K | 4,335 | 139.9 | — | — |
| Qwen4-35B-A3B (512K) | 207.5K | 2,421 | 115.9 | — | — |
| Qwen4-35B-A3B (1M) | 19.3K | 4,829 | 155.5 | 5,205 | 160.5 |
| Qwen4-35B-A3B (1M) | 100.4K | 3,410 | 123.0 | — | — |
| Qwen4-35B-A3B (1M) | 211.2K | 2,268 | 109.6 | — | 114.2 |
| Qwen3.5-35B-A3B | 12.4K | 5,098 | 152.4 | 5,949 | — |
| Qwen3.5-35B-A3B | 42.5K | 5,066 | 133.5 | — | — |
| Qwen3.5-35B-A3B | 90.2K | 3,599 | 105.9 | — | — |
| Gemma 4 26B-A4B-it | 12.6K | 5,949 | 139.7 | — | — |
| Gemma 4 26B-A4B-it | 43.0K | 5,122 | 125.1 | — | — |
| Gemma 4 26B-A4B-it | 95.3K | 3,904 | 107.5 | — | — |
| Gemma 4 31B-it | 12.6K | 1,610 | 44.6 | — | — |
| Gemma 4 31B-it | 43.7K | 1,246 | 41.7 | — | — |
| Gemma 4 31B-it | 81.7K | 988 | 37.8 | — | — |
| Gemma 4 31B-it (MTP3) | 12.7K | 1,216 | 101.1 | — | — |
| Gemma 4 31B-it (MTP3) | 41.5K | 966 | 69.9 | — | — |
| Gemma 4 31B-it (MTP3) | 83.2K | 750 | 50.1 | — | — |
| Qwen3.8-27B | 12.8K | 2,450 | 109.9 | — | — |
| Qwen3.8-27B | 45.0K | 1,818 | 85.7 | — | — |
| Qwen3.8-27B | 96.9K | 1,258 | 63.3 | — | — |

### One RTX 5070 Ti

| Model | Prompt | Prefill | Decode | Run 2 prefill | Run 2 decode |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 12K | 3,954 | 46.23 | — | — |
| Gemma 4 E4B (FA) | 12K | 5,445 | 20.43 | — | — |
| Gemma 4 E4B (p12-KV) | 12K | 3,662 | 22.54 | — | — |
| Gemma 4 E4B (p12-KV) | 42.2K | 3,586 | 22.88 | — | — |

## Baselines and memory

The V100 baseline used stock 1Cat-vLLM with FP16. Only Gemma 4 26B-A4B-it fit in these baseline runs.
It used 12.27 GiB per GPU with a 182K KV pool and decoded at 41.6 tokens/s in eager mode.
The default compiler encountered [1Cat-vLLM issue 1664](https://github.com/1CatAI/1Cat-vLLM/issues/1664).
On the RTX 5070 Ti, both models ran out of memory with `YUZURI_1CAT=0`. Gemma 4 E4B failed during loading at 14.16 GiB.

| V100 configuration | Architecture | Raw BF16 (GB, total) |
|---|---|---:|
| Qwen4-35B-A3B (48K) | 256-expert MoE + GDN + QSA + 20B PLE | 105.8 |
| Qwen4-35B-A3B (512K) | 256-expert MoE + GDN + QSA + 20B PLE | 105.8 |
| Qwen4-35B-A3B (1M) | 256-expert MoE + GDN + QSA + 20B PLE | 105.8 |
| Qwen3.5-35B-A3B | 256-expert MoE + GDN | 67.0 |
| Gemma 4 26B-A4B-it | 128-expert GeGLU MoE (SWA + Global) | 48.1 |
| Gemma 4 31B-it | Dense (SWA `D=256` + Global `D=512`) | 62.1 |
| Gemma 4 31B-it (MTP3) | Dense + 4-layer KV-shared `gemma-4-31B-it-assistant` | 63.0 |
| Qwen3.8-27B | Dense Hybrid (GDN + Full) | 52.0 |
| Muse-Glimmer-1.5-30B (1CatRT, DFlash2-7) | 4.0K | 3,741 | 101.5 | 3,749 | 96.5 |
| Muse-Glimmer-1.5-30B (1CatRT, DFlash2-7) | 15.6K | 3,569 | 98.2 | 3,569 | 100.3 |
| Muse-Glimmer-1.5-30B (1CatRT, DFlash2-7) | 62.5K | 2,921 | 97.1 | 2,899 | 98.0 |

The Gemma 4 31B assistant run averaged 2.84 accepted tokens and recorded zero KV escape drops.
Its 109.0 tokens/s is 2.16 times the 50.5 tokens/s measured with MTP off.

### Qwen4 host allocations

| Configured context | GPU KV tokens | CPU KV tokens | GPU indexer | Host PLE | Host KV |
|---|---:|---:|---:|---:|---:|
| 48K | 56.9K | 0 | — | 28.7 GiB | 0 |
| 512K | 60.1K | 513.5K | 0.38 GiB | 28.7 GiB | 8.5 GiB |
| 1M | 20.1K | 1,107K | 0.74 GiB | 28.7 GiB | 18.2 GiB |

The tiers are rounded independently. At `CTX=1048576` the combined pool held 1,127,232 tokens.
Two leaders each mapped 9.10 GiB of CPU overflow storage via `memfd_create`.
With `shmem_enabled=advise`, `ShmemPmdMapped` reached 4.95 GiB.
After two 196K runs, the 78 GiB host reported 17.3 GiB available.
These measurements describe allocation and shorter requests. They do not establish throughput at one million tokens.

With `P12_CACHE=1`, warm load time fell from 59–66 s to 47.3 s.
The four-thread `os.preadv` loader used two 16 MiB pinned buffers.
On 24 MoE shards the recorded speedups were 1.70× with cold NVMe reads and 3.13× with a warm page cache.

## Reproduce the measurements

Start one [server configuration](runtime.md#model-examples) at a time.
In a second terminal, choose targets below the configured limit. `K` means 1,024 tokens in `tools/bench.py`.
The tool estimates prompt length before tokenization. Check the actual length in each output row.
For a 131,072-token context, run:

```bash
python3 tools/bench.py --url http://127.0.0.1:8000 --chat --runs 2 --lengths 12K,40K,85K
```

The long-prompt check looks for the generated reference string and rejects reported cache hits by default.
Missing cache statistics are treated as zero. The short decode check reports cache counts separately.

Run the CUDA kernel benchmarks separately from serving measurements:

```bash
python3 tools/repro/bench_kernels.py --ctx 98304 --iters 30
```

## Kernel benchmarks

At 98,304 tokens, the following timings measure a single packed KV decode call.
`Hq` and `Hkv` count query and KV heads. The last two columns give milliseconds per call.

| GPU | Model or layout | D | Hq | Hkv | One query | Four queries |
|---|---|---:|---:|---:|---:|---:|
| V100 | Qwen3.5-35B | 256 | 4 | 1 | 0.423 | 0.522 |
| V100 | Qwen3.8-27B | 256 | 6 | 1 | 0.476 | 0.927 |
| V100 | Gemma 4 31B | 512 | 8 | 1 | 0.615 | 2.319 |
| RTX 5070 Ti | Upstream 4D BF16, zero drops | 256 | 4 | 1 | 0.337 | 0.369 |

Measured HBM2 read bandwidth across four V100s was 3,193 GB/s (about 798 GB/s per GPU).
The RTX 5070 Ti used CUDA 13.1 and has a peak GDDR7 bandwidth of 896 GB/s.
For a 14,336 × 5,120 matrix, `gemv_p12_bf16` produced the following timings on that card.

| M | Packed | cuBLAS BF16 | Packed bandwidth | Speedup |
|---:|---:|---:|---:|---:|
| 1 | 0.136 ms | 0.175 ms | 809.6 GB/s | 1.28× |
| 4 | 0.136 ms | 0.182 ms | 812.5 GB/s | 1.34× |

## Vulkan and Metal

These standalone kernel measurements were recorded at `19f3cae` before the alignment and subgroup checks changed.
GEMV speedup compares the BF16 and p12 kernels on the same device.
Effective bandwidth counts the original BF16 bytes. Raw bandwidth counts the packed bytes.
Unpack comparisons normalize signed zero. GEMV and GEMM use FP32 accumulation.
The CPU row reports absolute error against an FP32 reference.

| Device / Backend | Shape (BF16 -> P12) | Unpack Mismatches | BF16 GEMV | P12 GEMV (eff / raw BW) | Speedup | P12 GEMM (`M=16`) |
|---|---|---:|---|---|---:|---|
| **Mesa Lavapipe (CPU Vulkan)** | `256×512` (24.5% saved) | **0** | ref (`2.38e-7`) | max error `2.38e-7` | — | `M=1,3,7,16` PASS |
| **Apple M6 (Metal)** | `4096×4096` (`34 MB -> 25 MB`) | **0** | `0.289 ms` (`116 GB/s`) | **`0.160 ms`** (`210.4 / 158.0 GB/s`) | **1.81×** | — |
| **Apple M6 (Metal)** | `8192×4096` (`67 MB -> 50 MB`) | **0** | `0.578 ms` (`116 GB/s`) | **`0.380 ms`** (`176.4 / 132.5 GB/s`) | **1.52×** | `1.352 ms` (`0.79 TFLOP/s`) |
| **Apple M6 (Metal, DRAM-bound)** | `16384×8192` (`268 MB -> 202 MB`) | **0** | `2.059 ms` (`130 GB/s`) | **`1.573 ms`** (`170.7 / 128.2 GB/s`) | **1.31×** | — |
| **RTX 5070 Ti (Vulkan)** | `8192×4096` (`67 MB -> 50 MB`) | **0** | `0.088 ms` (`763 GB/s`) | **`0.042 ms`** (`1,601 / 1,202 GB/s`) | **2.10×** | `0.436 ms` (`2.47 TFLOP/s`) |
| **RTX 5070 Ti (Vulkan, DRAM-bound)** | `16384×8192` (`268 MB -> 202 MB`) | **0** | `0.674 ms` (`398 GB/s`) | **`0.246 ms`** (`1,093 / 821 GB/s`) | **2.75×** | — |

### Subgroup and unpack checks on December 13, 2026

With wgpu 0.33.0, both adapters reported a width range of 4–128. The runtime
checks passed on both. The table shows medians of four alternating runs per
version on the same 8,192 × 4,096 matrix (seed 7). Each run timed 100 GEMVs
after 20 warmups and 50 GEMMs after 10 warmups. GEMM used 16 input rows.

| Device | Version | p12 GEMV (ms) | p12 GEMM (ms) |
| --- | --- | ---: | ---: |
| Apple M6, Metal | `19f3cae` | 0.347 | 1.287 |
| Apple M6, Metal | Runtime check | 0.341 | 1.278 |
| RTX 5070 Ti, Vulkan | `19f3cae` | 0.055 | 0.426 |
| RTX 5070 Ti, Vulkan | Runtime check | 0.042 | 0.424 |

Both versions used the same subgroup math. RTX BF16 GEMV ranged from 0.087 to
0.168 ms in the runtime-check runs, so the speedup ratio is unstable.
The updated unpack matched all normalized BF16 words in one call. The older
version required two half-matrices to stay below the dispatch limit.
