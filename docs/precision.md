# Precision and test coverage

## Linear and MoE weights

The [weight format](../FORMAT.md) stores uncommon values separately from the fixed-width planes.
Finite BF16 values survive packing and unpacking. Both signed zeros decode to positive zero.
Compare zero-normalized input and output bits when checking a round trip.

The GPU round-trip tests include outliers such as `1e-20` and `1e8`.
Exact reconstruction applies to stored weights. Activation dtype, arithmetic and accumulation order can still affect [model outputs](accuracy.md).

- **Decode** (linear `M <= 12`, MoE `M <= 16`) reconstructs weights in FP32 registers and accumulates in FP32.
- **SM80+ prefill** with `--dtype bfloat16` unpacks BF16 weights into scratch space for BF16 Tensor Core operations.
- **SM70/SM75 prefill** with `--dtype half` shifts exponents into the FP16 range that represents BF16 significands exactly (biased exponents 110–142).
  The FP32 epilogue reverses the power-of-two scaling.
  Wider exponent spans use multiple windows with FP32 accumulation.
  Out-of-range escapes contribute FP32 residuals. Inter-layer activations remain FP16.

## GPU KV cache

`p12-KV` runs on `TRITON_ATTN` with head dimensions 128, 256 or 512.
SM80+ BF16 input retains its values when all escapes fit, with signed zero normalized.
SM70/SM75 FP16 input rounds from ten fraction bits to seven before packing.
To keep native FP16 KV on V100, use `P12_KV=0` with CPU overflow disabled.

| Head dimension | BF16 bytes | Inline bytes | With escape pool | Savings |
|---:|---:|---:|---:|---:|
| 128 | 256 | 208 | 216 | 15.6% |
| 256 | 512 | 400 | 408 | 20.3% |
| 512 | 1,024 | 784 | 792 | 22.7% |

Sizes are per K or V vector for one token and one KV head.
The examples include eight bytes per vector for the default pool with 16- or 64-token blocks.
They exclude cursor and counter storage, allocator overhead and other runtime memory.
The first forward allocates these pools outside the engine's KV budget.
Layers sharing KV storage use the same pools.

### Escape overflow

K and V each have a fixed escape slice per physical block and KV head.
The default capacity is `max(32, 2 * block_size)` entries.
Writing slot zero resets a reused block. Rejected draft tokens can occupy entries until reuse.

If a vector's escapes cannot fit, the kernel drops that vector's escape entries.
High outliers clamp to the window boundary with their sign preserved. Low outliers decode as zero.
Either case can change attention results.

- Increase `YUZURI_1CAT_P12_KV_ESC_PER_BLOCK` before launch to reserve more space.
- The Python hook warns on detected drops. `YUZURI_1CAT_P12_KV_STRICT=1` raises an error at the check.
  Checks run on eager or prefill steps, so detection can be delayed during CUDA graph replay.
- With `prometheus_client` installed, monitor `llm_fold12_p12_kv_escape_drops_total` by `kind` (`k` or `v`).

## Verification

The reported GPU suites passed on SM70 ([102 tests on V100](../tools/repro/setup_v100_sm70.log)) and SM120 (51 tests on RTX 5070 Ti).
[CI](../.github/workflows/ci.yml) runs CPU tests and compiles five CUDA libraries for SM70, SM75, SM80, SM89, SM90 and SM120.
Compilation alone does not validate end-to-end serving on those GPUs.
