# LLM-Fold12 1CatRT MOD

Lossless 12-bit P12 (`LLM-Fold12`) integration patchset for [1CatRT](https://github.com/1CatAI/1CatRT) on SM70 (Tesla V100-SXM2-16GB).

## What is included

- **Bit-exact 12-bit P12 dense projections** (`p12_gemm.cu`, `p12_pack.rs`, `LinearWeight::P12`): SM70 HMMA884 decode (`M <= 8`) with fused 4-way NVLink DirectPush + fused `gemm_p12_swiglu` + cuBLASLt FP16 prefill.
- **Bit-exact 12-bit P12 routed MoE** (`moe_p12_bridge.cu`, `csrc/p12_moe.cu`): zero-sync SM70 WMMA Tensor Core prefill (`M >= 32`) + fused ungrouped/grouped decode (`p12_moe_fwd_h16` / `p12_moe_fwd_grouped_h16`).
- **Bit-exact 12-bit P12 PLE** (`ple_ngram_p12.bin`): zero-VRAM RAM-mapped lossless PLE with 8 KiB L1 FP16 LUT, stride-aligned prefetch, parallel prefill decode, and background page-cache warm-up.
- **Fused `hc_combine` gate scaling** (`hc_mix.cu` / `qwen4_moe/moe.rs`): removes 40 per-layer scaling launches per decode step.
- **Derived VRAM & KV budgeting** (`tools/plan_1catrt.py`, `qwen4_moe/buffers.rs`): live `cudaMemGetInfo` KV maximization and derived `hc_1hop` affordability with zero hand-picked thresholds.

## Apply & Build

```bash
git clone https://github.com/1CatAI/1CatRT ~/1CatRT
git -C ~/1CatRT checkout "$(cat 1catrt_mod/base_commit.txt)"
./1catrt_mod/apply.sh ~/1CatRT

cmake -S ~/1CatRT/csrc/sm70 -B ~/1CatRT/build/cpp -G Ninja
ninja -C ~/1CatRT/build/cpp 1cat_sm70

(cd ~/1CatRT/crates && cargo build --release --bin onecat)
```

## Serve

```bash
BACKEND=1catrt MODEL=/path/to/model ./serve.sh
```
