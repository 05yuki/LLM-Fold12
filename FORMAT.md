# LLM-Fold12 (`p12` / `p12-KV`) Bit-Level Format Specification

This specification covers linear and MoE weights, GPU KV blocks, FP8 decode and per-layer embeddings.
See [precision and test coverage](docs/precision.md) for runtime behavior and [the CUDA sources](csrc/) for the implementations.

### Compatibility with Yuzuri

This repository defines the **Fold12 static LUT** layout. The packer selects up to 15
frequent exponents per matrix and keeps sparse exceptions in CSR. Codes depend on the matrix LUT.
[Yuzuri](https://github.com/05yuki/yuzuri/blob/main/docs/details.md#format)
maintains its own kernels. Its static weights use a contiguous exponent window.
Its hot slots use a LUT with an escape ring. The kt-kernel P12B arena has its own header.
Exchange BF16 checkpoints and repack on load. Packed buffers are runtime-specific.

---

## 1. BF16 Bit Layout Recap

Each `bfloat16` value occupies 16 bits (`uint16_t b`).

```text
Bit:    15   14 13 12 11 10  9  8    7  6  5  4  3  2  1  0
      +----+-----------------------+------------------------+
      |  S |     E (8-bit exp)     |    M (7-bit mantissa)  |
      +----+-----------------------+------------------------+
```

The format preserves the sign and seven fraction bits. It represents the exponent using a four-bit code.
Weights use a lookup table. KV vectors use a contiguous exponent window with a bounded escape pool.
Actual storage depends on the number of exceptions and the metadata described below.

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

### Register decode for one element

```c
uint32_t e = (code < 8) ? ((lut_lo >> (code * 8)) & 0xFFu)
                        : ((lut_hi >> ((code - 8) * 8)) & 0xFFu);
uint32_t f32_bits = (code == 15u) ? 0u
                  : (((sm & 0x80u) << 24) | (e << 23) | ((sm & 0x7Fu) << 16));
float val = __uint_as_float(f32_bits);
```

After the dense loop, each escape in `rowptr[r] .. rowptr[r+1]` contributes `ev[k] * x[ecol[k]]` in FP32.

For one matrix with the layout above, the two planes occupy `1.5 * rows * cols` bytes.
Add 16 bytes for the lookup table, `4 * (rows + 1)` bytes for row pointers and `8 * nnz` bytes for escape columns and values.
The 25% reduction applies to the planes alone. Metadata and alignment reduce the net savings.

---

## 3. `p12-KV` Inline Paged KV Format

The `p12_kv` hook uses [`csrc/p12_kv.cu`](csrc/p12_kv.cu).
The five-dimensional layout below uses `kv_cache[num_blocks, 2, block_size, num_kv_heads, packed_elems]`.
The hook also accepts a four-dimensional upstream layout. Both use the same per-vector record.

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

- **Storage per K or V vector.** The examples include the default escape pool for 16- or 64-token blocks.
  They exclude the separate block cursors, drop counters and allocator overhead.
  - `D = 128`: `208 B` inline (`+8 B` pool = `216 B`) vs `256 B` (**15.6% net saved**)
  - `D = 256`: `400 B` inline (`+8 B` pool = `408 B`) vs `512 B` (**20.3% net saved**)
  - `D = 512`: `784 B` inline (`+8 B` pool = `792 B`) vs `1024 B` (**22.7% net saved**)
- **Per-Block Self-Reclaiming Escape Pool (`esc_pool[num_blocks * num_kv_heads * esc_per_block]`, `uint32_t`)**:
  - K and V use separate pools. Each physical block and KV head gets `max(32, block_size * 2)` entries per pool by default.
    Override this with `YUZURI_1CAT_P12_KV_ESC_PER_BLOCK`.
    A 16-token block gets 32 entries (128 bytes). A 64-token block gets 128 entries (512 bytes).
    Layers sharing the same KV backing storage also share escape pools.
  - Each entry packs `(dim << 16) | raw_bf16_u16`, and `meta.y` stores the absolute offset `bh_idx * esc_per_block + local_cur` inside `esc_pool`.
  - Writing slot zero resets the block cursor on the packing stream. Rejected MTP draft slots can retain entries until the block is reused.
  - Unwritten slots (e.g., `0xFF` garbage in freshly allocated blocks) fail `meta.w == P12_KV_MAGIC` and decode cleanly to `0.0` without touching `esc_pool` (enforced in unpack, single-query decode, and multi-query decode).
  - If a vector's escapes exceed the remaining capacity, the kernel records zero escapes for that vector and increments `esc_drop[0]` by the number dropped.
    Values above the exponent window clamp to code 14 with fraction `0x7F` and the original sign.
    Values below the window retain code 15 and decode to zero.

### Precision and monitoring

With no dropped escapes, finite BF16 inputs round-trip except for `-0.0`, which becomes `+0.0`.
FP16 inputs round to BF16 before packing. Unpacking cannot restore the discarded fraction bits.
The Python hook checks for dropped escapes during eager execution and prefill.
It warns by default and raises on detection with `YUZURI_1CAT_P12_KV_STRICT=1`.
Detection can be delayed during CUDA graph replay. See [monitoring](docs/precision.md#escape-overflow).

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

The Qwen4 example used about 28.65 GiB of packed PLE storage for 38.15 GiB of BF16 data.
The CPU multi-shard gather (`p12_ple_gather_cpu`) and CUDA/UVA single-table gather (`p12_ple_gather_cuda`) support BF16, FP16 and FP32 output.

## Vulkan and Metal weight buffers

The [WGSL backend](vulkan/p12_vulkan.py) implements the weight layout in section 2.
Decode codes with the LUT stored alongside the matrix. The NumPy and PyTorch packers
can assign different code numbers to the same exponents.
The WGSL packer accepts positive widths divisible by eight. For GEMV and GEMM only,
the runtime pads an incomplete 16-column vector with eight zeros and code 15.
CSR indices and the original packed buffers stay unchanged.
The subgroup kernels assume a 32-lane reduction per row. On GPUs advertising
subgroups, startup checks both GEMV kernels and the tiled GEMM against exact
integer sums with distinct rows and partial workgroups. A failed comparison or
pipeline validation error selects the portable workgroup reductions.
Both unpack passes spread large dispatches over two dimensions to respect
the device limit per axis.

---

## 6. Format Variants Across LLM-Fold12 and Yuzuri

All four binary variants share the same 12-bit BF16 decomposition (`sm` sign+mantissa byte, 4-bit exponent code `0..14` via a 16-byte LUT with `15` for `+0.0`/escape, and zero-normalized `-0.0 -> +0.0`), but differ in LUT selection and escape container:

| Variant | LUT | Escape Container | Primary Consumer |
| --- | --- | --- | --- |
| `p12-lut` (Section 2) | Arbitrary Top-15 `exp_lut[16]` | CSR (`rowptr`, `ecol`, `ev`) | `LLM-Fold12` (`csrc/p12_v2.cu`, `csrc/p12_moe.cu`, `csrc/p12_lora.cu`, `vulkan/p12_vulkan.py`) |
| `p12-window` | Contiguous 15-exponent window `[base..base+14, 0]` passed as `exp_lut[16]` | CSR (`rowptr`, `ecol`, `ev`) | `yuzuri` static linear/MoE (`p12_runtime.py`) sharing `LLM-Fold12` core kernels |
| `p12-hot-slot` | Per-matrix Top-15 `exp_lut[16]` | Per-slot `rowspan[rows]` (`uint32 off, len`) + shared `esc_ring` (`uint32` packed col+bf16) | `yuzuri` VMM hot-lend slots (`p12_hot_arena.cu`) |
| `P12B-arena` | Per-expert Top-15 `lut[16]` at header offset `+48` | Flat `esc_idx[esc_count]` (`uint32`) + `esc_val[esc_count]` (`uint16`) inside each expert blob | `kt-kernel` CPU AVX2 arena (`kt-kernel-bf16-p12-arena.patch`) & `yuzuri` GPU arena unpack (`p12_hot_arena.cu`) |

### `p12-lora` (`csrc/p12_lora.cu`)

Bit-exact BF16 LoRA decode kernels (`p12_lora_shrink_bf16`, `p12_lora_expand_add_bf16`) reuse `p12-lut` encoding with two runtime conventions:

- **`B^T` coalesced layout:** `lora_B` is packed transposed as `[in_dim, out_dim]` so warp lanes read contiguous elements along the rank-`r` reduction.
- **Static CUDA-graph-safe escape buffers:** Each adapter slot pre-allocates a fixed escape capacity `max_esc = max(256, R * C // 64)` (over 10× typical real-adapter escape rates of ~0.015%), allowing in-place repacking on adapter load without changing device pointers. Supports `n_slices ∈ {1, 2}`, per-token `weight_indices`, and SM120 Programmatic Dependent Launch (PDL).

### `P12B-arena` 64-byte Expert Header (`csrc/p12_common.cuh`: `P12BArenaHeader`)

Each expert matrix in a `P12B` CPU/GPU arena begins with a 64-byte little-endian header:

- `+0` (`uint32`): `magic` (`0x42323150`, ASCII `"P12B"`), `+4`: `version`, `+8`: `flags`, `+12`: `rows`, `+16`: `cols`
- `+20` (`uint32`): `esc_count`, `+24`: `esc_cap`
- `+28` (`uint32`): `off_sm`, `+32`: `off_ex`, `+36`: `off_row_esc`, `+40`: `off_esc_idx`, `+44`: `off_esc_val`
- `+48` (`uint8[16]`): `lut[16]` (Top-15 exponents, `lut[15] = 0`)
- Within each row of `ex`, 32-column chunks pack columns `0..15` in low nibbles and `16..31` in high nibbles for AVX2 `vpshufb` decode; tail columns `< 32` pack adjacent pairs.

