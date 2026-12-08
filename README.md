# LLM-Fold12

**12-bit BF16 (`p12`) linear & MoE weights + 12-bit BF16-precision KV cache (`p12-KV`) for unmodified Hugging Face BF16 checkpoints.**

Point `MODEL=` at a supported unmodified Hugging Face BF16 `safetensors` checkpoint (see [Supported Engines & Architectures](#supported-engines--architectures)) to cut weight VRAM by ~25% with zero offline conversion. Weight storage and reconstruction are **lossless and bit-exact (`0` BF16 weight bit mismatches)** across all supported GPUs (SM70–SM120), including SM70/SM75 FP16 Tensor Core prefill via exact `[110, 142]` exponent shifting, multi-window FP32 accumulation, and FP32 out-of-range escape residuals (see [Precision Scope & Verification](#precision-scope--verification) for activation dtype, accumulation order, and SM70 `p12-KV` rounding details). Beyond basic 12-bit BF16 weight packing (cf. vLLM RFC #63626), LLM-Fold12 adds four production paths: (1) lossless BF16 weight prefill on SM70/SM75 FP16 Tensor Cores, (2) inline `p12-KV` paged cache compression, (3) zero-copy `p12-PLE` host embedding compression, and (4) 2-tier `p12` `memfd` CPU overflow KV.

- **End-to-end serving verified**: **4× Tesla V100-SXM2-16GB (`sm_70`)** on [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM) `main` (`f3a1e1f5`, `102/102` CPU+CUDA unit tests PASS), and **RTX 5070 Ti 16GB (`sm_120` Blackwell, CUDA 13.1)** on **upstream `vllm 0.34.0`** via `vllm.general_plugins` auto-load (`51/51 PASS`).
- **Multi-arch CI**: `sm_70`, `sm_75`, `sm_80`, `sm_89`, `sm_90`, and `sm_120` compile-verified in GitHub Actions alongside CPU format & seam unit tests.

> **Naming, Plugin & Spec**: Repository / distribution: **LLM-Fold12** (`llm-fold12`) · Python packages: `yuzuri_1cat` (and top-level `llm_fold12` alias) · vLLM plugin entry point: `vllm.general_plugins` (`llm_fold12 = yuzuri_1cat.plugin:register`, active once installed; set `YUZURI_1CAT=0` to disable, whereas `PYTHONPATH` / `_boot.py` requires opt-in `YUZURI_1CAT=1`) · Env prefix: `YUZURI_1CAT_*` (legacy `P12_*` aliases kept). See [FORMAT.md](FORMAT.md) for the bit-level spec and [tools/repro/setup_v100_sm70.log](tools/repro/setup_v100_sm70.log) for a dated 4× V100 `102/102 PASS` build/test log.

---

## Quickstart

```bash
git clone https://github.com/05yuki/LLM-Fold12.git
cd LLM-Fold12

# 1. Build all 5 CUDA libraries for your GPU arch and run all CPU + GPU tests
./setup.sh

# 2. (Optional) Install as a standard vLLM plugin — no PYTHONPATH or sitecustomize needed
pip install --no-build-isolation --no-deps -e .
# vLLM / 1Cat-vLLM auto-loads `llm_fold12` in all processes (set YUZURI_1CAT=0 to disable):
YUZURI_1CAT_P12_LINEAR=1 YUZURI_1CAT_P12_MOE=1 YUZURI_1CAT_P12_KV=1 \
  vllm serve /path/to/gemma-4-26B-A4B-it --dtype half --kv-cache-dtype float16 --attention-backend TRITON_ATTN --tensor-parallel-size 4

# Or use the all-in-one launcher (auto-detects GPU arch, MoE/VL/Hybrid, TP; works with or without pip install):
MODEL=/path/to/Qwen4-35B-A3B CTX=49152 MTP=3 ./serve.sh       # 100% GPU-resident KV (56.9K pool)
MODEL=/path/to/Qwen4-35B-A3B CTX=524288 MTP=3 ./serve.sh      # 512K 2-tier GPU+CPU memfd p12 overflow
MODEL=/path/to/Qwen4-35B-A3B CTX=1048576 MTP=3 ./serve.sh     # 1M ctx in 18.2 GiB RAM (2-rank memfd p12; set shmem_enabled=advise for 2 MiB PMD)
MODEL=/path/to/Qwen3.5-35B-A3B CTX=131072 ./serve.sh
MODEL=/path/to/gemma-4-26B-A4B-it CTX=131072 ./serve.sh
MODEL=/path/to/gemma-4-31B-it CTX=86016 MTP=3 ./serve.sh       # auto-detects sibling gemma-4-31B-it-assistant
MODEL=/path/to/Qwen3.8-27B CTX=131072 MTP=3 ./serve.sh

# 3. Verify cold prefill (cached_tokens == 0), post-TTFT decode speed, and needle recall (supports any lengths, e.g. 12K,40K,85K or 18.2K,89.0K,176.6K)
python3 tools/bench.py --url http://127.0.0.1:8000 --chat --runs 2 --lengths 12K,40K,85K

# 4. Reproduce 24-piece NLL, RULER (MK-NIAH + 5-hop VT), Quality Check PPL, and CUDA kernel benchmarks
python3 tools/repro/nll_eval.py score --url http://127.0.0.1:8000 --out nll.json
python3 tools/repro/ruler_eval.py --url http://127.0.0.1:8000 --lengths 16K,64K
python3 tools/repro/ppl_check.py --url http://127.0.0.1:8000 --model <served-name>
python3 tools/repro/bench_kernels.py --ctx 98304 --iters 30
```

---

## Supported Engines & Architectures

Hooks attach via seam-checked runtime inspection (`python/yuzuri_1cat/_seam.py`): when an engine carries its own mechanism or a layer/signature does not match, the hook **bypasses cleanly to the engine's native path** and logs `on / tree / off / gone` at startup rather than aborting on minor version strings.

| Component | Verified / Supported Scope | Fallback on Unsupported |
|---|---|---|
| **Serving engine** | **E2E verified**: [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM) `main` (`f3a1e1f5`, 4× V100 `sm_70`) and **upstream `vllm 0.34.0`** (RTX 5070 Ti `sm_120`, plugin auto-load). | Incompatible hook bypasses to native vLLM path (`off` / `tree`). |
| **`p12_linear`** | Unquantized BF16 `Linear` layers; fused gate+up activations on `LlamaMLP`, `Qwen2MLP`, `Qwen3MLP`, `Qwen2MoeMLP`, `Gemma4MLP` (`bias=None`). | Non-BF16 or unmatched MLP runs native `UnquantizedLinearMethod`. |
| **`p12_moe`** | Unquantized BF16 `FusedMoE` (`silu` or `gelu_pytorch_tanh`, `has_bias=False`, `H, N % 16 == 0`). | Unsupported activation/bias runs native `UnquantizedFusedMoEMethod`. |
| **`p12_kv`** | `TRITON_ATTN` with `head_dim ∈ {128, 256, 512}`, FP16/BF16 KV (mutually exclusive with `OVERFLOW_KV_GB > 0`). | Other backends / head dims run native attention & KV cache. |
| **`cpu_overflow_kv` (QSA Seam 6) / `qwen4_config_compat`** | Qwen4-specific hooks: 2-tier GPU/CPU overflow for `Qwen4ExpQSAAttention` (indexer caches stay on GPU, per-layer 4-token-span GPU hot cache, inline `p12` CPU overflow KV cutting RAM & PCIe by 21.9%, 2-rank `memfd_create` + `SCM_RIGHTS` sharing with 2 MiB VA-aligned PMD hugepages when `tp_size > total_num_kv_heads`, GPU prefill pack + double-buffered GPU unpack, single-call C++ bridge `p12_qsa_bridge_cuda_ext`, deep QSA-split FULL CUDA graphs, zero-bridge Eagle multistep index reuse, and overflow-safe `do_kv_cache_update`) and Qwen4 config compatibility. | Bypassed automatically on models without `Qwen4ExpQSAAttention` or Qwen4 config keys. |

---

## Measured Results on 4× Tesla V100-SXM2-16GB (64 GB Total VRAM, 1Cat-vLLM `main` `f3a1e1f5`)

All rows were re-measured on 2026-12-08 under `MEM_GUARD=1` with `1Cat-vLLM main` (`f3a1e1f5`, `v1.6.0` + `#1728`) and bit-exact SM70 prefill, launching `serve.sh` with only `MODEL`, `CTX`, and `MTP` (`tools/plan_launch.py` derived `UTIL`, `CHUNK`, `OVERFLOW_KV_GB`, and `GEMM_ATTN_KB` automatically). Numbers are 2-run medians via `tools/bench.py --chat --runs 2` on cold prompts (`cached_tokens == 0`); decode speed is post-TTFT `(completion_tokens - 1) / (t_end - t_first_token)` excluding prefill, and needle PASS is a coarse recall check (output quality is verified separately via PPL/NLL below).

| Model | Architecture | Raw BF16 | Stock 1Cat-vLLM (FP16, same 4× V100) | LLM-Fold12 Packed / GPU | GPU KV Pool | Short Decode | Long-Context (Cold Prefill / Decode / Needle) |
|---|---|---:|---|---:|---:|---:|---|
| **Qwen4-35B-A3B (`48K` GPU-only)** | 256-expert MoE + GDN + QSA + 20B PLE | 105.8 GB | OOM | 12.87 GiB/GPU *(+28.7 GiB PLE in host RAM)* | **56.9K** *(100% GPU)* | 246.2 tok/s (MTP3) | 21.0K: `5,184` (`r2: 5,972`) / **`245.0`** (`r2: 252.8`) PASS · 26.5K: `4,944` (`r2: 5,661`) / **`242.4`** PASS *(all KV stays in HBM2; zero CPU/PCIe spill)* |
| **Qwen4-35B-A3B (`512K` `memfd` `p12`)** | 256-expert MoE + GDN + QSA + 20B PLE | 105.8 GB | OOM | 12.92 GiB/GPU *(+28.7 GiB PLE + **8.5 GiB** 2-rank `memfd` `p12`)* | **573.5K** *(60.1K GPU + 513.5K CPU; 0.38 GiB GPU indexer)* | 253.3 tok/s (MTP3) | 19.7K: `5,481` (`r2: 6,427`) / **`258.2`** · 97.5K: `4,335` / **`139.9`** · 207.5K: `2,421` / **`115.9`** **6/6 PASS** *(60.1K GPU tier keeps ≤48K on GPU; 2-rank `memfd` + `p12` + 2 MiB PMD cuts CPU KV RAM from ~26 GiB to 8.5 GiB)* |
| **Qwen4-35B-A3B (`1M` `memfd` `p12`)** | 256-expert MoE + GDN + QSA + 20B PLE | 105.8 GB | OOM | 12.99 GiB/GPU *(+28.7 GiB PLE + **18.2 GiB** 2-rank `memfd` `p12`)* | **1,127K** *(20.1K GPU + 1,107K CPU; 0.74 GiB GPU indexer)* | 234.2 tok/s (MTP3) | 19.3K: `4,829` (`r2: 5,205`) / **`155.5`** (`r2: 160.5`) · 100.4K: `3,410` / **`123.0`** · 211.2K: `2,268` / **`109.6`** (`r2: 114.2`) **6/6 PASS** *(0.74 GiB indexer shrinks GPU KV to 20.1K so ≥19K spills to CPU; 2-rank `memfd` + `p12` + 2 MiB PMD fits 1M in 18.2 GiB RAM)* |
| **Qwen3.5-35B-A3B** | 256-expert MoE + GDN | 67.0 GB | OOM | 12.11 GiB | 237.8K `p12-KV` (100% GPU) | 165.3 tok/s (no MTP) | 12.4K: `5,098` (`r2: 5,949`) / `152.4` PASS · 42.5K: `5,066` / `133.5` PASS · 90.2K: `3,599` / `105.9` PASS |
| **Gemma 4 26B-A4B-it** | 128-expert GeGLU MoE (SWA + Global) | 48.1 GB | `12.27 GiB/GPU` · `182K` KV · `41.6 tok/s` (`--enforce-eager`; default compile hits [1Cat-vLLM#1664](https://github.com/1CatAI/1Cat-vLLM/issues/1664)) | 9.38 GiB | 493.6K `p12-KV` (100% GPU) | 165.7 tok/s (no MTP) | 12.6K: `5,949` / `139.7` PASS · 43.0K: `5,122` / `125.1` PASS · 95.3K: `3,904` / `107.5` PASS |
| **Gemma 4 31B-it** | Dense (SWA `D=256` + Global `D=512`) | 62.1 GB | OOM | 11.32 GiB | 95.2K `p12-KV` (100% GPU) | 50.5 tok/s (no MTP) | 12.6K: `1,610` / `44.6` PASS · 43.7K: `1,246` / `41.7` PASS · 81.7K: `988` / `37.8` PASS |
| **Gemma 4 31B-it (MTP3)** | Dense + 4-layer KV-shared `gemma-4-31B-it-assistant` | 63.0 GB | OOM | 11.54 GiB | 86.6K `p12-KV` (100% GPU) | **109.0 tok/s** (MTP3, **2.16×**) | 12.7K: `1,216` / **`101.1`** PASS · 41.5K: `966` / **`69.9`** PASS · 83.2K: `750` / **`50.1`** PASS **6/6 PASS** *(mean accepted `2.84`, `p12-KV` drops=0)* |
| **Qwen3.8-27B** | Dense Hybrid (GDN + Full) | 52.0 GB | OOM | 9.77 GiB | 271.5K `p12-KV` (100% GPU) | 131.6 tok/s (built-in MTP3) | 12.8K: `2,450` / `109.9` PASS · 45.0K: `1,818` / `85.7` PASS · 96.9K: `1,258` / `63.3` PASS |

## Measured Results on Single RTX 5070 Ti 16GB (`sm_120` Blackwell, Upstream `vllm 0.34.0`)

Plugin auto-loaded (`pip install -e .`, no `PYTHONPATH`), native `--dtype bfloat16`, `--enforce-eager`, measured with `tools/bench.py` (`--chat` on instruction-tuned models; 2-run median):

| Model | Setup | Raw BF16 | Stock `vllm 0.34.0` (`YUZURI_1CAT=0`) | LLM-Fold12 Packed / GPU | GPU KV Pool | Short Decode | Long-Context (Cold Prefill / Decode / Needle) |
|---|---|---:|---|---:|---:|---:|---|
| **Qwen3.5-9B** | 1× 5070 Ti · `p12` linear (FA) | **18.00 GiB** *(>16 GB)* | **OOM** *(exceeds 16 GB VRAM)* | **13.51 GiB** (-25%) | **28.7K** | **45.92 tok/s** | 12K: `3,954` / `46.23` **PASS** (2/2) |
| **Gemma 4 E4B** | 1× 5070 Ti · `p12` linear only (FA) | **14.92 GiB** | **OOM** *(CUDA OOM during load at 14.16 GiB)* | **12.59 GiB** | **37.7K** | **20.46 tok/s** | 12K: `5,445` / `20.43` **PASS** (2/2) |
| **Gemma 4 E4B** | 1× 5070 Ti · `p12` linear + **`p12-KV`** | **14.92 GiB** | **OOM** *(same)* | **12.59 GiB** | **44.0K** (+16.6%) | **22.44 tok/s** | 12K: `3,662` / `22.54` **PASS** · 42.2K: `3,586` / `22.88` **PASS** |

### Why Bit-Exact BF16 Weights Instead of 4-Bit Quantization?

On 4× V100, 4-bit quantized paths such as NVFP4 + DFlash2 in 1Cat-vLLM reach ~260 tok/s on Qwen3.8-27B by cutting weight bandwidth 4×, at the cost of offline quantization/calibration, reduced weight precision, and maintaining a matched draft model. **LLM-Fold12 targets the opposite point on the Pareto frontier**: serving **unmodified Hugging Face BF16 weights** (`0` weight bit mismatches across storage, decode, and prefill on SM70–SM120; inter-layer activations stay FP16 on SM70/SM75 `--dtype half`) directly from `safetensors` on day 0 with zero offline conversion and zero calibration data — for workloads sensitive to weight quantization and for BF16 models that physically exceed 64 GB raw VRAM.

### Quality Check (`Gemma 4 26B-A4B-it`, Chat-Templated 214-Token Technical Response)

Evaluated on the same 214-token assistant turn (`<|turn>user ... <|turn>model <|thought>\n<thought|>...`) across HF Transformers BF16 CPU reference and 4× V100 (`--dtype half`):

- **HF Transformers BF16 CPU reference** (dual-socket EPYC host, no vLLM/FP16/`p12`): **`PPL = 15.12`** (`nll = 2.7157`).
- **Stock 1Cat-vLLM FP16 (`--enforce-eager`, 4× V100)**: **`PPL = 15.12`** (`nll = 2.7160`) — FP16 weights do not collapse in eager mode. With stock default `torch.compile` enabled on SM70 (no `LLM-Fold12`), output collapses (`PPL = 21.7M` on this prompt / `525K` on raw text). The cause is the stock unquantized MoE kernel's in-place output on SM70: it writes its result into its input and returns that tensor behind the opaque `moe_forward` op, and Inductor reuses the input's buffer ([1Cat-vLLM#1664](https://github.com/1CatAI/1Cat-vLLM/issues/1664)). `VLLM_SM70_DISABLE_UNQUANTIZED_MOE_INPLACE=1` alone brings stock back (`nll = 2.7016` against `2.6848` in eager mode, on a 58-token chat-templated reply). `LLM-Fold12` keeps the in-place output off whenever Inductor compiles the model (`sm70_moe_inplace_compile`).
- **LLM-Fold12 `p12` weights + FP16 KV (`P12_KV=0`, eager, 4× V100)**: **`PPL = 15.00`** (`nll = 2.7078`).
- **LLM-Fold12 `p12` weights + `p12-KV` (`P12_KV=1`, eager, 4× V100)**: **`PPL = 14.90`** (`nll = 2.7015`; per-token logprob diff vs `P12_KV=0`: `mean = +0.0063`, `mean_abs = 0.0696`, `max_abs = 0.6542`). In-serving KV round-trip across all 30 layers measured `max_abs(unpacked - bf16_rounded) = 0.0` and `drops = 0`.
- **LLM-Fold12 default `serve.sh` config (`P12_KV=1`, `torch.compile` ON, `131K` ctx, bit-exact prefill — same config as the `165.7 tok/s` / `493.6K` KV table row)**: **`PPL = 15.06`** (`nll = 2.7119`, delta `-0.0038` nats vs HF BF16 CPU reference).
- *Note on raw non-templated prompts on `-it` models*: feeding raw text without `<|turn>user` pushes token logprobs into the `-20..-31` OOD tail where the 128-expert MoE router is chaotically bimodal (`~60` vs `~100`, reproducible even by 1-line `key.bfloat16().half(), value.bfloat16().half()` with `P12_KV=0`). Set `P12_KV=0` on V100 if you require strict 10-bit FP16 KV parity instead of 7-bit BF16 KV.

### 24-Piece Paired NLL & RULER Long-Context Eval (`Gemma 4 31B-it` & `Qwen4-35B-A3B`, 4× V100)

Reproducible via `tools/repro/nll_eval.py` (24 public-domain English + Japanese passages, `16,336` tokens on Gemma 4) and `tools/repro/ruler_eval.py` (cold `cached_tokens == 0` 4-key multi-needle `MK-NIAH` + 5-hop variable tracking `VT-5hop`):

- **Gemma 4 31B-it SM70 `p12-KV` paired 24-piece NLL (`P12_KV=0` raw FP16 KV vs `P12_KV=1` + `MTP=3`)**:
  `raw FP16 KV = 7.5389` vs `SM70 p12-KV + MTP3 = 7.5455` (**`ΔNLL = +0.0066 nats`, `SE = 0.0250`, `z = +0.35`** — statistically indistinguishable from zero across 24 pieces / 16,336 tokens; note bare non-templated passages on `-it` models compare `on` vs `off` only).
- **Gemma 4 31B-it (`p12-KV=1, MTP=3`) RULER**:
  - `16K` (`16,255 / 16,216` tok, cold): `MK-NIAH 4/4 PASS` (14.4s) · `VT-5hop PASS` (16.4s)
  - `64K` (`65,392 / 65,353` tok, cold): `MK-NIAH 4/4 PASS` (79.0s) · `VT-5hop PASS` (82.5s) -> **`4/4 ALL PASS`**
- **Qwen4-35B-A3B (`512K` 2-tier `memfd` `p12` overflow, `MTP=3`) RULER**:
  - `32K` (`32,654 / 32,606` tok, cold, GPU tier): `MK-NIAH 4/4 PASS` (8.0s) · `VT-5hop PASS` (6.0s)
  - `128K` (`130,935 / 130,887` tok, cold, CPU `memfd` `p12` overflow tier): `MK-NIAH 4/4 PASS` (52.7s) · `VT-5hop PASS` (49.4s) -> **`4/4 ALL PASS`**

### Quality Check (`Qwen4-35B-A3B`, 4× V100)

All runs below launched via `serve.sh` with `MEM_GUARD=1` (systemd `MemoryMax`, `MemorySwapMax=0`, `choom -n 1000`, and a `MemAvailable` watchdog).

NLL was measured over 24 fixed prose pieces (12 Japanese pieces of 500 chars from `ja-kokoro` and 12 English pieces of 1,000 chars from `en-holmes`) at `MTP=0`:

- Baseline (`CHUNK=1024`, `YUZURI_1CAT_QSA_HEAD_PAD=0`, `YUZURI_1CAT_P12_MOE_FAST_H16=0`): two independent launches measured `1.894207` and `1.894688` across all 24 pieces (`diff = +0.000834`, `SE = 0.003178`, `z = +0.26`; English subset `diff = +0.005018`, `z = +1.54`). A second baseline pair measured `1.897586` and `1.894359` (`diff = -0.003154`, `SE = 0.003638`, `z = -0.87`).
- `YUZURI_1CAT_QSA_HEAD_PAD=1` alone (`CHUNK=1024`): `1.895398` (`diff = +0.001380`, `SE = 0.002942`, `z = +0.47`; repeat `z = -0.12`).
- `YUZURI_1CAT_P12_MOE_FAST_H16=1` alone (`CHUNK=1024`, `UTIL=0.89`): `1.898695` vs `1.897360` matched baseline (`diff = +0.001564`, `SE = 0.003858`, `z = +0.41`).
- Both hooks enabled at `CHUNK=1024` (`UTIL=0.89`): `1.899976` (`diff = +0.002939`, `SE = 0.003957`, `z = +0.74`).
- Both hooks enabled at `CHUNK=4096` (`UTIL=0.89`): `1.897232` (`diff = +0.000170`, `SE = 0.003691`, `z = +0.05`; Japanese `z = -0.04`, English `z = +0.16`).

Warm load with `P12_CACHE=1` dropped from 59–66 s to **47.3 s** via 4-thread zero-copy `os.preadv` + reusable `2 × 16 MiB` pinned async H2D streaming (`1.70×` faster cold NVMe / `3.13×` faster warm pagecache on 24 MoE shards), and `p12_ple` registers its packed shards in one contiguous `cudaHostRegisterMapped` buffer. At **`CTX=1048576` (1M)** with `shmem_enabled=advise`, 2-rank `memfd_create` + inline `p12` overflow holds `1,127,232` KV tokens in **`18.20 GiB` total physical RAM** (`9.10 GiB × 2` leaders, `0 B` `/dev/shm` usage) with **`4.95 GiB` (`5,189,632 kB`) `ShmemPmdMapped`** (100% 2 MiB TLB entries on touched hugepages) and **`17.3 GiB` `MemAvailable`** remaining on a 78 GiB host after 2× 196K runs.

### Kernel Benchmarks: V100 (`sm_70`) & RTX 5070 Ti (`sm_120`)

- **4× V100 (`sm_70`, `3,193 GB/s` total / `~798 GB/s` per GPU measured HBM2 read)**:
  - `p12-KV` Shared-KV Multi-Query FlashDecoding (`98,304` ctx): `Qwen3.5-35B` (`D=256, Hq=4, Hkv=1`): `0.423 ms` (`q_len=1`) / `0.522 ms` (`q_len=4`, **3.21×** vs per-query); `Qwen3.8-27B` (`D=256, Hq=6, Hkv=1`): `0.476 ms` (`q_len=1`) / `0.927 ms` (`q_len=4`, **1.97×**); `Gemma 4 31B` (`D=512, Hq=8, Hkv=1`): `0.615 ms` (`q_len=1`) / `2.319 ms` (`q_len=4`).
- **RTX 5070 Ti (`sm_120` Blackwell, 70 SMs, GDDR7 896 GB/s peak, CUDA 13.1 — reproducible via `tools/repro/bench_kernels.py`)**:
  - `gemv_p12_bf16` `[14336 × 5120]`: **`0.136 ms` (`809.6 GB/s`)** vs cuBLAS BF16 `0.175 ms` (`M=1`, **1.28×**) / **`0.136 ms` (`812.5 GB/s`, 90.7% GDDR7 peak)** vs `0.182 ms` (`M=4`, **1.34×**), 0 bit mismatches, 25% less weight VRAM.
  - 4D upstream-layout `p12-KV` BF16 (`98,304` ctx, `D=256, Hq=4, Hkv=1`, `drops=0`): **`0.337 ms`** (`q_len=1`) / **`0.369 ms`** (`q_len=4`, `0.092 ms/tok`).

---

## Precision Scope (What Is and Isn't Bit-Exact)

- **Packed linear & MoE expert weights (all GPUs)**: Stored bit-for-bit in 12-bit `p12` Top-15 Exponent LUT planes + CSR escape tables (`-0.0` normalized to `+0.0`). Non-BF16 checkpoints and unsupported MoE activations (only `silu` and `gelu_pytorch_tanh` are fused) automatically step aside. Directly verified on GPU (`tests/test_p12_roundtrip.py`, `tests/test_p12_moe_roundtrip.py`: **0 bit mismatches**, including `1e-20` and `1e8` outliers).
- **Decode path (`M <= 12` linear, `M <= 16` MoE)**: Reconstructs every packed BF16 weight bit identically into FP32 in registers and accumulates in FP32. Supports both FP16 (`--dtype half`) and native BF16 (`--dtype bfloat16`) I/O.
- **Prefill path (`M > 12` linear, `M > 16` MoE)**:
  - **SM80+ (`--dtype bfloat16`)**: Unpacks bit-exact BF16 weights directly into BF16 scratch for BF16 Tensor Core cuBLAS.
  - **SM70 / SM75 (`--dtype half`)**: Bit-exact BF16 weight computation on FP16 Tensor Cores (`cuBLAS` linear / `gate_up_act` / `lm_head` and fused SMEM-PRMT WMMA MoE). Maps Top-15 LUT exponents into FP16's zero-rounding-for-BF16 range `[110, 142]` via signed power-of-2 shifts (undoing `2^(-S)` in FP32 epilogue), splits rare bimodal LUTs (`span > 32`) into disjoint FP32-accumulated windows without altering packing density, and accumulates any remaining out-of-range CSR escapes in FP32 (`k_esc_oob_rows_h16` coalesced `TILE_M=8` / WMMA `warp_has_esc`). Inter-layer activations `x, y` remain FP16.
- **`p12-KV` cache (`YUZURI_1CAT_P12_KV=1`)**:
  - **Backend & mutual exclusion**: Hooks `TRITON_ATTN` only and is mutually exclusive with `cpu_overflow_kv` (`OVERFLOW_KV_GB > 0`). On SM80+, `serve.sh` uses FlashAttention-2/3 by default; pass `P12_KV=1 ./serve.sh` to select `TRITON_ATTN` + `p12-KV`.
  - **SM80+ (`--dtype bfloat16`)**: Bit-exact for BF16 K/V, staging `uint16_t` BF16 in shared memory during decode without FP16 clamping.
  - **SM70 / SM75 (`--dtype half`)**: Rounds FP16 K/V (10-bit mantissa) to BF16 (7-bit mantissa via `f32_to_bf16_rn`) — **not** bit-exact against FP16 KV.
  - **Per-block escape pool, KV sharing, overflow clamping, CUDAGraph & MTP**: Each `(physical_block, kv_head)` owns `YUZURI_1CAT_P12_KV_ESC_PER_BLOCK` entries (default `max(32, block_size * 2)` = `8 B/token` (`128 B` per 16-token block / `512 B` per 64-token block) = `2.0%` of packed `D=256` KV, allocated outside vLLM's KV budget on first forward; net VRAM savings including the pool are **15.6%** at `D=128`, **20.3%** at `D=256`, **22.7%** at `D=512`). Pools are keyed by physical `kv_cache` backing storage so KV-sharing layers (e.g. Gemma 4 `is_kv_shared_layer`) read the donor layer's pool. Cursors reset automatically on block reuse (`slot % block_size == 0`); if a single block overflows, high outliers (`e > base + 14`) clamp to the 15-exponent window boundary (preserving sign) while incrementing `esc_drop[0]` and warning to `stderr`, incrementing the Prometheus counter `llm_fold12_p12_kv_escape_drops_total{kind="k"|"v"}` (when `prometheus_client` is installed), or raising under `YUZURI_1CAT_P12_KV_STRICT=1`. Under full CUDAGraph replay, `_choose_splits` is fixed at capture time and `_check_ring_overflow` runs on eager/prefill steps; rejected MTP draft slots on non-zero offsets hold their escape entries until block reuse.
- **Verification scope**: CPU + CUDA GPU unit tests pass on both **SM70 (4× V100, `102/102 PASS`)** and **SM120 (RTX 5070 Ti, `51/51 PASS`)**. GitHub Actions CI runs the CPU/format-reference, upstream-seam & compile-hook tests and compiles all 5 CUDA kernels across `sm_70`, `sm_75`, `sm_80`, `sm_89`, `sm_90`, and `sm_120`. End-to-end serving is verified on both **`1Cat-vLLM main` (`f3a1e1f5`, 4× V100 `sm_70`)** and **upstream `vllm 0.34.0` (single RTX 5070 Ti `sm_120`, plugin auto-load)**.

---

## Architecture & Runtime Hooks

Core `p12` linear, MoE, and KV hooks attach via seam-checked runtime hooks (`python/yuzuri_1cat/_seam.py`) and step aside if signatures do not match:

1. **`p12_linear` + `csrc/p12_v2.cu`** — Hooks `UnquantizedLinearMethod` (≥2M-element BF16 projections, replacing packed `.weight` with an empty placeholder `Parameter`), untied `ParallelLMHead` (`p12` chunked packing + `gemv_p12_h16` with `MTPQPN8Head` compatibility), `sm70_uva_embedding` untied offload fallback, `sm_80+` hardware L2 persistence (`p12_l2_persist_pin`) for GDN/Mamba recurrent state, and standard SwiGLU/GeGLU MLPs (`LlamaMLP`, `Qwen2MLP`, `Qwen3MLP`, `Qwen2MoeMLP`, `Gemma4MLP`). Includes optional Gemma 4 fused attention/layer hooks (`YUZURI_1CAT_P12_GEMMA4_FUSE=0` to disable).
2. **`p12_moe` + `csrc/p12_moe.cu` + `_p12_cache.py`** — Hooks `UnquantizedFusedMoEMethod` (both `unquantized_fused_moe_method` and legacy `layer`) for gated MoE (`silu` / `gelu_pytorch_tanh`, `has_bias=False`, `H, N % 16 == 0`) with zero-sync GPU expert grouping on decode, fused SMEM-PRMT + FP16 WMMA (`MT=128, BK=64`) on SM70 prefill, and 4-thread `os.preadv` + double-buffered pinned async H2D disk cache loading.
3. **`p12_kv` + `csrc/p12_kv.cu`** — 12-bit BF16-precision KV cache inside `TRITON_ATTN` (5D `1Cat-vLLM` layout + 4D upstream `vllm` `main` `55298a8` `customize_spec` layout) + Shared-KV Multi-Query cooperative FlashDecoding.
4. **`sm70_fp8_decode` + `csrc/sm70_fp8_decode.cu`**, **`triton_gemm_prefill`**, **`triton_decode_segments`** — SM70/SM75 `TRITON_ATTN` decode & prefill kernels (disabled automatically on SM80+).
5. **`cpu_overflow_kv` (`cpu_overflow/{_shm_p12,_core_seams,_qsa_hot_cache,_qsa_seam,_v2_graphs}.py`) & `hybrid_kv_page_scale`** — O(1) GPU-first 2-tier KV overflow with inline `p12` compression (`-21.9%` RAM & PCIe, GPU pack + double-buffered GPU unpack), 2-rank `memfd_create` + `SCM_RIGHTS` sharing with 2 MiB VA-aligned PMD hugepage `mmap` (`p12_shm_mmap_aligned`), and power-of-2 hybrid KV block scaling (`kv_cache_utils` + upstream `kv_cache_planning`).
6. **`sm70_moe_inplace_compile` & `compile_cache_factors`** — Under Inductor the stock SM70 MoE's in-place output stays off ([1Cat-vLLM#1664](https://github.com/1CatAI/1Cat-vLLM/issues/1664)); `--enforce-eager` and the eager backend keep 1Cat's choice. vLLM's `torch.compile` cache key gains the `YUZURI_1CAT_*` variables that choose the hooks and a digest of the package's Python sources, so artifacts compiled without the package, or with other hooks on, are not loaded.

## Related Work & Inspiration

- **ZipServ** (Fan et al., ASPLOS '26, [`arXiv:2603.17435`](https://arxiv.org/abs/2603.17435)) — Fixed-width exponent codes + outlier separation fused into GEMV; `p12` widens 3-bit (7 exponents, 96.7–97.5% coverage) to a 4-bit **Top-15 Exponent LUT** (99.97–99.98% coverage, absorbing bimodal `exp=3` rows in one slot).
- **DFloat11** (Zhang et al., 2025, [`arXiv:2504.11651`](https://arxiv.org/abs/2504.11651)) & **ZipNN** (Hershcovitch et al., 2024, [`arXiv:2411.05239`](https://arxiv.org/abs/2411.05239)) — Lossless BF16 exponent/mantissa separation.
- **Cloudflare Unweight** (`Cf-TR-2026.04`) — Verbatim escape handling for rare exponent values.
- **vLLM RFC [#63626](https://github.com/vllm-project/vllm/issues/63626)** (2026-10-26) — The same 12-bit layout for BF16 dense weights in vLLM (sign+mantissa byte, 4-bit exponent index over a 15-exponent window, CSR exceptions, converted at load), with a Triton GEMV for decode, measured on GB10.

## License

Apache-2.0 — see [LICENSE](LICENSE).
