# LLM-Fold12 (`p12` / `p12-KV`) Bit-Level Format Specification

This document specifies the exact bit layouts implemented by `csrc/p12_v2.cu`, `csrc/p12_moe.cu`, `csrc/p12_kv.cu`, and `csrc/sm70_fp8_decode.cu`.

---

## 1. BF16 Bit Layout Recap

Every IEEE-754 `bfloat16` value occupies 16 bits (`uint16_t b`):

```text
Bit:    15   14 13 12 11 10  9  8    7  6  5  4  3  2  1  0
      +----+-----------------------+------------------------+
      |  S |     E (8-bit exp)     |    M (7-bit mantissa)  |
      +----+-----------------------+------------------------+
```

In trained LLM BF16 weights and KV activations, the 8-bit exponent `E` has ~2.6 bits of entropy: 99.97–99.985% of all elements fall within just **15 distinct non-zero exponent values**, while `S` and `M` are nearly uniform and incompressible.

---

## 2. `p12` Weight Format (Top-15 Exponent LUT + CSR Escapes)

Used by `p12_linear` (`csrc/p12_v2.cu`) and `p12_moe` (`csrc/p12_moe.cu`).

### Per-Tensor Planes (`[rows, cols]`, `cols % 4 == 0`; 128-bit `uint4` fast path at `cols % 16 == 0`, `vec4` fallback for `cols % 4 == 0`)

1. **`sm` (`uint8_t[rows, cols]`)** — 1 byte per element:
   ```text
   Bit:    7    6  5  4  3  2  1  0
         +----+---------------------+
         |  S |   M (7-bit mant.)   |
         +----+---------------------+
   sm = ((b >> 8) & 0x80) | (b & 0x7F)
   ```
2. **`ex` (`uint8_t[rows, cols / 2]`)** — 4 bits per element (two elements packed per byte):
   ```text
   Bit:    7  6  5  4    3  2  1  0
         +------------+------------+
         |  c_{2i+1}  |   c_{2i}   |   (each 4-bit code in 0..15)
         +------------+------------+
   ```
   - `code in 0..14`: index into the per-tensor (or per-expert) 16-byte exponent lookup table `exp_lut[16]`.
   - `code == 15`: **zero (`+0.0`) or CSR escape**.
3. **`exp_lut[16]` (`uint8_t[16]`, passed as two `uint64_t` registers `lut_lo, lut_hi`)**:
   - Entries `0..14` store the 15 most frequent non-zero BF16 exponents (`1..254`) in the tensor/expert.
   - Entry `15` is always `0x00` (so `code == 15` decodes directly to `0.0f` in the dense main loop).
   - Non-contiguous LUT slots absorb bimodal distributions (such as dead rows at BF16 `exp = 3` in Qwen3.5-35B-A3B) in a single slot without inflating escapes.
4. **CSR Escape Table (`rowptr[rows + 1]` `int32`, `ecol[nnz]` `int32`, `ev[nnz]` `float32`)**:
   - Stores the exact BF16 value widened losslessly to `float32` (`ebits.view(torch.bfloat16).float()`, read as `const float* eval` in CUDA) for any non-zero element whose exponent is not in `exp_lut[0..14]` (typically 0.01–0.03% of elements).
   - `-0.0` (`0x8000`) is normalized to `+0.0` (`0x0000`) during packing.

### 3-Instruction Register Decode (per element)

```c
uint32_t e = (code < 8) ? ((lut_lo >> (code * 8)) & 0xFFu)
                        : ((lut_hi >> ((code - 8) * 8)) & 0xFFu);
uint32_t f32_bits = (code == 15u) ? 0u
                  : (((sm & 0x80u) << 24) | (e << 23) | ((sm & 0x7Fu) << 16));
float val = __uint_as_float(f32_bits);
```

After the dense main loop accumulates `sm` + `ex`, any CSR escapes for row `r` (`rowptr[r] .. rowptr[r+1]`) add `ev[k] * x[ecol[k]]` in FP32. Total storage is **12 bits/weight + ~0.02% CSR overhead** (~24.9% VRAM reduction vs BF16, 0 bit mismatches).

---

## 3. `p12-KV` Inline Paged KV Format

Used by `p12_kv` (`csrc/p12_kv.cu`) inside vLLM's paged `kv_cache[num_blocks, 2, block_size, num_kv_heads, packed_elems]`.

Each `(block, slot, kv_head)` vector of dimension `D` (`D in {128, 256, 512}`) is packed inline into a **16-byte-aligned** record of `packed_bytes(D) = align16(D + D/2 + 16)` bytes:

```text
Offset (bytes)   Size        Field
--------------------------------------------------------------------------
0                D           sm[D]      (uint8: S | M[6:0])
D                D / 2       ex[D / 2]  (uint8: two 4-bit exp offsets 0..14, 15=zero/esc)
D + D/2          16          meta (uint4, 16-byte aligned):
                               meta.x = base_exp (uint32: contiguous 15-exp window start)
                               meta.y = esc_off  (uint32: absolute index in per-block esc_pool)
                               meta.z = esc_cnt  (uint32: number of escapes for this vector)
                               meta.w = 0x5031324B ("P12K" magic guard)
```

- **Storage per vector** (packed inline bytes; net savings below include the 8 B/token per-block escape pool allocated outside vLLM's KV budget on first forward):
  - `D = 128`: `208 B` inline (`+8 B` pool = `216 B`) vs `256 B` (**15.6% net saved**)
  - `D = 256`: `400 B` inline (`+8 B` pool = `408 B`) vs `512 B` (**20.3% net saved**)
  - `D = 512`: `784 B` inline (`+8 B` pool = `792 B`) vs `1024 B` (**22.7% net saved**)
- **Per-Block Self-Reclaiming Escape Pool (`esc_pool[num_blocks * num_kv_heads * esc_per_block]`, `uint32_t`)**:
  - Each `(physical_block, kv_head)` owns a fixed slice of `esc_per_block` entries (`YUZURI_1CAT_P12_KV_ESC_PER_BLOCK`, default `max(32, block_size * 2)` = `32` entries / `128 B` per 16-token block on 1Cat-vLLM, or `128` entries / `512 B` per 64-token block on upstream `vllm 0.34.0` — an invariant `8 B/token` = `2.0%` of packed `D=256` KV, `>20×` headroom over the ~0.015% real escape rate). Pools are keyed by physical `kv_cache` backing storage so KV-sharing layers (e.g. Gemma 4 `is_kv_shared_layer`) read the donor layer's escape pool.
  - Each entry packs `(dim << 16) | raw_bf16_u16`, and `meta.y` stores the absolute offset `bh_idx * esc_per_block + local_cur` inside `esc_pool`.
  - **Automatic reclamation on block reuse**: Before packing, `p12_kv_reset_reused_blocks_kernel` resets `esc_blk_cur[pblk * num_kv_heads + h] = 0` for any token landing on slot 0 of a physical block (`flat_slot % block_size == 0`) on the same CUDA stream, so reused KV blocks reclaim their escape slice automatically with zero race during prefill and no monotonic saturation over long-running servers.
  - Unwritten slots (e.g., `0xFF` garbage in freshly allocated blocks) fail `meta.w == P12_KV_MAGIC` and decode cleanly to `0.0` without touching `esc_pool` (enforced in unpack, single-query decode, and multi-query decode).
  - If a single `(block, kv_head)` slice ever exceeds `esc_per_block`, overflowed high-magnitude outliers (`e > base + 14`) are clamped to the 15-exponent window boundary (`code = 14`, `mantissa = 0x7F`, preserving sign) rather than zeroed to `0.0`, while incrementing `esc_drop[0]`; Python monitors `esc_drop[0]` periodically on eager/prefill steps (not during CUDAGraph replay), logging a warning to `stderr` (or raising `RuntimeError` under `YUZURI_1CAT_P12_KV_STRICT=1`).
- **Precision note**: Bit-exact for BF16 KV (`--dtype bfloat16` on SM80+, staging `uint16_t` BF16 in shared memory during decode without FP16 clamping); on SM70/SM75 (`--dtype half`), upstream FP16 K/V (10-bit mantissa) is rounded to BF16 (7-bit mantissa via `f32_to_bf16_rn`). Mutually exclusive with `cpu_overflow_kv` (`OVERFLOW_KV_GB > 0`).

---

## 4. `fp8_e5m2` → `fp16` Bit Identity (`csrc/sm70_fp8_decode.cu`)

IEEE-754 `fp8_e5m2` (`1` sign, `5` exponent with bias 15, `2` mantissa) shares the exact sign, exponent width, and exponent bias of IEEE-754 `float16` (`1` sign, `5` exponent with bias 15, `10` mantissa). Therefore, for all 256 byte values (normals, subnormals, zeros, `±inf`, and `NaN`):

```text
fp16_bits = (uint16_t)fp8_e5m2_byte << 8
```

Implemented in one instruction on SM70/SM75 via `__byte_perm` into `half2`.

---

## 5. `p12_ple` Sharded N-gram / PLE Embedding Format (`csrc/p12_ple.cu`)

Used by `p12_ple` (`python/yuzuri_1cat/hooks/p12_ple.py`) for large unmodified BF16 N-gram / Per-Layer Embedding tables (e.g., Qwen4-35B-A3B 20B PLE: 128 shards × `[1,250,028, 128]` = `38.15 GiB` raw BF16).

Each shard `[rows, D]` (`D % 4 == 0`, Qwen4 `D = 128`) is packed on-the-fly during checkpoint streaming without materializing the full uncompressed table:

1. **`sm` (`uint8_t[rows, D]`)**: `((b >> 8) & 0x80) | (b & 0x7F)` (`1 B/elem`).
2. **`ex` (`uint8_t[rows, D / 2]`)**: two 4-bit codes per byte (`0..14` → `exp_lut[c]`, `15` → `+0.0` or escape) (`0.5 B/elem`).
3. **`exp_lut[16]` (`uint8_t[16]`)**: per-shard Top-15 non-zero BF16 exponents (`exp_lut[15] = 0`).
4. **`esc_bitmap` (`uint8_t[(rows + 7) / 8]`)**: 1 bit per row; `0` skips escape lookup for >97% of rows (`0.125 B/row`, replacing a `4 B/row` CSR `rowptr`).
5. **Sorted Escape Triples (`esc_row` `int32[nnz]`, `esc_col` `uint16[nnz]`, `esc_val` `uint16[nnz]` raw BF16 bits)**: binary-searched only when `esc_bitmap` is set.

Total storage is **~1.5005 bytes/elem (~24.9% saved vs BF16, `38.15 GiB -> ~28.65 GiB`, 0 bit mismatches)**, supporting both CPU multi-shard gather (`p12_ple_gather_cpu`) and CUDA/UVA single-table gather (`p12_ple_gather_cuda`) to BF16, FP16, or FP32.
