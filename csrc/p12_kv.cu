// SPDX-License-Identifier: Apache-2.0
// p12_kv.cu: Inline-layout 12-bit BF16-precision KV cache (p12-KV; bit-exact for BF16 KV on SM80+,
//            BF16 7-bit mantissa on SM70/SM75 FP16) + zero-sync GPU packer + block gather-unpacker +
//            Shared-KV Multi-Query Cooperative FlashDecoding.
//
// Inline vector layout inside vLLM's kv_cache [num_blocks, 2, block_size, num_kv_heads, packed_elems]:
//   packed_bytes(D) = D + D/2 + 16  (always 16-byte aligned; packed_elems = packed_bytes / 2):
//     [0 .. D-1]            : sm[D]   (uint8_t: sign bit 7 + 7-bit mantissa; 0 if code == 15)
//     [D .. 3*D/2 - 1]      : ex[D/2] (uint8_t: 4-bit exponent offset 0..14, 15 = 0.0 or escape)
//     [3*D/2 .. 3*D/2 + 15] : uint4 meta = {base_u32, esc_off, esc_cnt, P12_KV_MAGIC}
//
// Multi-Query Shared-KV FlashDecoding (q_len > 1, e.g. MTP3 q_len=4 or self-speculative verify):
//   A single CTA decodes each K/V tile ONCE into shared memory and shares it across up to
//   Q_BLK = 4 query positions x all GQA heads — cutting long-context KV HBM reads by up to 4x!
//
// Portable across SM70-SM120, zero register spills, CUDA-Graph safe.

#include <cuda_fp16.h>
#include "p12_common.cuh"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef __linux__
#include <sys/mman.h>
#include <sched.h>
#include <unistd.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

static inline int p12_kv_check_launch(const char* tag) {
    cudaError_t _e = cudaGetLastError();
    if (_e != cudaSuccess) {
        fprintf(stderr, "[LLM-Fold12] CUDA launch error in %s: %s (%d)\n",
                tag, cudaGetErrorString(_e), (int)_e);
    }
    return (int)_e;
}

constexpr uint32_t P12_KV_MAGIC = 0x5031324Bu;

__device__ __forceinline__ float decode_p12(uint32_t b, uint32_t code, uint32_t base) {
    uint32_t bits = ((b & 0x80u) << 24) | ((base + code) << 23) | ((b & 0x7Fu) << 16);
    return (code == 15u) ? 0.0f : __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t decode_p12_u16(uint32_t b, uint32_t code, uint32_t base) {
    uint32_t bits = ((b & 0x80u) << 8) | ((base + code) << 7) | (b & 0x7Fu);
    return (code == 15u) ? (uint16_t)0 : (uint16_t)bits;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}

template <bool IO_BF16>
__device__ __forceinline__ uint16_t decode_p12_smem(uint32_t b, uint32_t code, uint32_t base) {
    if constexpr (IO_BF16) {
        return decode_p12_u16(b, code, base);
    } else {
        return __half_as_ushort(__float2half(decode_p12(b, code, base)));
    }
}

template <bool IO_BF16>
__device__ __forceinline__ uint16_t bf16_u16_to_smem(uint16_t u) {
    if constexpr (IO_BF16) {
        return u;
    } else {
        return __half_as_ushort(__float2half(bf16_to_f32(u)));
    }
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// ---------------------------------------------------------------------------
// 1. Inline GPU Packer
// ---------------------------------------------------------------------------
// 1a. Per-block escape cursor reset on block reuse (slot % block_size == 0).
//     Runs immediately before p12_kv_pack_inline_kernel on the same stream so
//     even a prefill writing slots 0..block_size-1 simultaneously is race-free
//     and reclaims 100% of a reused block's escape slice automatically.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) p12_kv_reset_reused_blocks_kernel(
    const int64_t* __restrict__ slot_mapping,
    uint32_t* __restrict__ esc_blk_cur,
    int num_tokens,
    int block_size,
    int num_kv_heads
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_tokens) return;
    int64_t flat_slot = slot_mapping[idx];
    if (flat_slot < 0) return;
    if ((flat_slot % block_size) == 0) {
        size_t pblk = (size_t)(flat_slot / block_size);
        for (int h = 0; h < num_kv_heads; ++h) {
            esc_blk_cur[pblk * (size_t)num_kv_heads + (size_t)h] = 0u;
        }
    }
    p12_pdl_trigger();
}

// ---------------------------------------------------------------------------
// 1b. Inline Packer: pack [num_tokens, num_kv_heads, D] -> kv_cache
//     Uses a per-(block, kv_head) escape pool that self-reclaims on block reuse.
// ---------------------------------------------------------------------------
template <int HEAD_DIM, bool SRC_BF16>
__global__ void __launch_bounds__(32, 8) p12_kv_pack_inline_kernel(
    const void* __restrict__ src_raw,
    int64_t src_s0, int64_t src_s1,
    const int64_t* __restrict__ slot_mapping,
    uint8_t* __restrict__ dst_cache,
    int64_t dst_blk_bytes, int64_t dst_slot_bytes, int64_t dst_head_bytes,
    uint32_t* __restrict__ esc_pool,
    uint32_t* __restrict__ esc_blk_cur,
    uint32_t* __restrict__ esc_drop,
    uint32_t esc_per_block,
    int block_size,
    int num_kv_heads
) {
    const int vec_id = blockIdx.x;
    const int tok = vec_id / num_kv_heads;
    const int h = vec_id - tok * num_kv_heads;
    const int64_t flat_slot = slot_mapping[tok];
    if (flat_slot < 0) return;

    const int lane = threadIdx.x;
    __shared__ uint16_t hist[256];
    for (int i = lane; i < 256; i += 32) hist[i] = 0;
    __syncwarp();

    constexpr int EPT = HEAD_DIM / 32;
    const int d0 = lane * EPT;
    uint16_t vals[EPT];

    const int64_t src_off = (int64_t)tok * src_s0 + (int64_t)h * src_s1 + d0;
    if constexpr (SRC_BF16) {
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(src_raw) + src_off;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) vals[i] = sp[i];
    } else {
        const __half* sp = reinterpret_cast<const __half*>(src_raw) + src_off;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) vals[i] = f32_to_bf16_rn(__half2float(sp[i]));
    }

    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        uint16_t u = vals[i];
        if (u != 0u && u != 0x8000u) {
            uint32_t e = (u >> 7) & 0xFFu;
            atomicAdd((unsigned int*)&hist[e & ~1u], (e & 1u) ? 0x00010000u : 0x00000001u);
        }
    }
    __syncwarp();

    int best_cov = -1;
    int best_base = 112;
    for (int b = lane; b <= 241; b += 32) {
        int cov = 0;
        #pragma unroll
        for (int k = 0; k < 15; ++k) cov += (int)hist[b + k];
        if (cov > best_cov) {
            best_cov = cov;
            best_base = b;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        int oc = __shfl_xor_sync(0xffffffffu, best_cov, off);
        int ob = __shfl_xor_sync(0xffffffffu, best_base, off);
        if (oc > best_cov || (oc == best_cov && ob < best_base)) {
            best_cov = oc;
            best_base = ob;
        }
    }
    const uint32_t base = (uint32_t)best_base;

    const int64_t blk = flat_slot / block_size;
    const int64_t off = flat_slot - blk * block_size;
    uint8_t* vec_ptr = dst_cache + blk * dst_blk_bytes + off * dst_slot_bytes + (int64_t)h * dst_head_bytes;
    uint8_t* sm_out = vec_ptr;
    uint8_t* ex_out = vec_ptr + HEAD_DIM;

    int lane_esc = 0;
    uint32_t lane_esc_buf[EPT];
    #pragma unroll
    for (int i = 0; i < EPT; i += 2) {
        uint16_t u0 = vals[i];
        uint16_t u1 = vals[i + 1];
        uint32_t e0 = (u0 >> 7) & 0xFFu;
        uint32_t e1 = (u1 >> 7) & 0xFFu;
        bool nz0 = (u0 != 0u && u0 != 0x8000u);
        bool nz1 = (u1 != 0u && u1 != 0x8000u);
        uint32_t c0 = (nz0 && e0 >= base && e0 <= base + 14u) ? (e0 - base) : 15u;
        uint32_t c1 = (nz1 && e1 >= base && e1 <= base + 14u) ? (e1 - base) : 15u;
        sm_out[d0 + i] = (c0 == 15u) ? 0u : (uint8_t)(((u0 >> 8) & 0x80u) | (u0 & 0x7Fu));
        sm_out[d0 + i + 1] = (c1 == 15u) ? 0u : (uint8_t)(((u1 >> 8) & 0x80u) | (u1 & 0x7Fu));
        ex_out[(d0 + i) >> 1] = (uint8_t)(c0 | (c1 << 4));
        if (nz0 && c0 == 15u) lane_esc_buf[lane_esc++] = ((uint32_t)(d0 + i) << 16) | (uint32_t)u0;
        if (nz1 && c1 == 15u) lane_esc_buf[lane_esc++] = ((uint32_t)(d0 + i + 1) << 16) | (uint32_t)u1;
    }

    int scan = lane_esc;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, scan, o);
        if (lane >= o) scan += n;
    }
    int total_esc = __shfl_sync(0xffffffffu, scan, 31);
    int my_off = scan - lane_esc;

    p12_pdl_wait();
    uint32_t ring_base = 0;
    if (lane == 0) {
        uint4* meta_ptr = reinterpret_cast<uint4*>(vec_ptr + HEAD_DIM + (HEAD_DIM >> 1));
        if (total_esc > 0) {
            size_t bh_idx = (size_t)blk * (size_t)num_kv_heads + (size_t)h;
            uint32_t local_cur = atomicAdd(&esc_blk_cur[bh_idx], (uint32_t)total_esc);
            if (local_cur + (uint32_t)total_esc <= esc_per_block) {
                uint32_t abs_off = (uint32_t)(bh_idx * (size_t)esc_per_block) + local_cur;
                ring_base = abs_off;
                *meta_ptr = make_uint4(base, abs_off, (uint32_t)total_esc, P12_KV_MAGIC);
            } else {
                atomicAdd(&esc_drop[0], (uint32_t)total_esc);
                *meta_ptr = make_uint4(base, 0u, 0u, P12_KV_MAGIC);
                ring_base = 0xFFFFFFFFu;
            }
        } else {
            *meta_ptr = make_uint4(base, 0u, 0u, P12_KV_MAGIC);
        }
    }
    ring_base = __shfl_sync(0xffffffffu, ring_base, 0);
    if (total_esc > 0) {
        if (ring_base != 0xFFFFFFFFu) {
            for (int i = 0; i < lane_esc; ++i) {
                esc_pool[ring_base + my_off + i] = lane_esc_buf[i];
            }
        } else if (lane_esc > 0) {
            // Escape slice overflowed: clamp large outliers (e > base + 14) to the window
            // boundary (code=14, mantissa=0x7F, preserving sign) rather than zeroing them.
            #pragma unroll
            for (int i = 0; i < EPT; i += 2) {
                uint16_t u0 = vals[i];
                uint16_t u1 = vals[i + 1];
                uint32_t e0 = (u0 >> 7) & 0xFFu;
                uint32_t e1 = (u1 >> 7) & 0xFFu;
                bool nz0 = (u0 != 0u && u0 != 0x8000u);
                bool nz1 = (u1 != 0u && u1 != 0x8000u);
                bool hi0 = nz0 && (e0 > base + 14u);
                bool hi1 = nz1 && (e1 > base + 14u);
                if (hi0 || hi1) {
                    uint8_t eb = ex_out[(d0 + i) >> 1];
                    uint32_t c0 = eb & 0xFu;
                    uint32_t c1 = (eb >> 4) & 0xFu;
                    if (hi0) {
                        c0 = 14u;
                        sm_out[d0 + i] = (uint8_t)(((u0 >> 8) & 0x80u) | 0x7Fu);
                    }
                    if (hi1) {
                        c1 = 14u;
                        sm_out[d0 + i + 1] = (uint8_t)(((u1 >> 8) & 0x80u) | 0x7Fu);
                    }
                    ex_out[(d0 + i) >> 1] = (uint8_t)(c0 | (c1 << 4));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Gather-Unpack active blocks for prefill/extend
// ---------------------------------------------------------------------------
template <int HEAD_DIM, bool DST_BF16>
__global__ void __launch_bounds__(32, 8) p12_kv_unpack_blocks_inline_kernel(
    const uint8_t* __restrict__ src_cache,
    int64_t src_blk_bytes, int64_t src_slot_bytes, int64_t src_head_bytes,
    const uint32_t* __restrict__ esc_ring,
    uint32_t ring_cap,
    const int32_t* __restrict__ block_ids,
    void* __restrict__ dst_raw,
    int block_size,
    int num_kv_heads
) {
    const int vec_id = blockIdx.x;
    const int h = vec_id % num_kv_heads;
    const int tmp = vec_id / num_kv_heads;
    const int slot = tmp % block_size;
    const int bi = tmp / block_size;
    const int phys_blk = block_ids[bi];
    const int lane = threadIdx.x;

    const uint8_t* vec_ptr = src_cache
        + (int64_t)phys_blk * src_blk_bytes
        + (int64_t)slot * src_slot_bytes
        + (int64_t)h * src_head_bytes;
    const uint4 meta = __ldg(reinterpret_cast<const uint4*>(vec_ptr + HEAD_DIM + (HEAD_DIM >> 1)));
    const bool valid = (meta.w == P12_KV_MAGIC);
    const uint32_t base = meta.x;

    constexpr int EPT = HEAD_DIM / 32;
    const int d0 = lane * EPT;
    const uint8_t* sm_p = vec_ptr + d0;
    const uint8_t* ex_p = vec_ptr + HEAD_DIM + (d0 >> 1);

    if constexpr (DST_BF16) {
        uint16_t* out_p = reinterpret_cast<uint16_t*>(dst_raw) + (size_t)vec_id * HEAD_DIM;
        if (!valid) {
            #pragma unroll
            for (int i = 0; i < EPT; ++i) out_p[d0 + i] = 0u;
            return;
        }
        #pragma unroll
        for (int i = 0; i < EPT; i += 2) {
            uint8_t eb = ex_p[i >> 1];
            out_p[d0 + i] = decode_p12_u16(sm_p[i], eb & 0xFu, base);
            out_p[d0 + i + 1] = decode_p12_u16(sm_p[i + 1], eb >> 4, base);
        }
        __syncwarp();
        if (meta.z > 0u && meta.y <= ring_cap && meta.z <= ring_cap - meta.y) {
            for (uint32_t ei = lane; ei < meta.z; ei += 32) {
                uint32_t entry = __ldg(esc_ring + meta.y + ei);
                uint32_t dim = entry >> 16;
                if (dim < (uint32_t)HEAD_DIM) out_p[dim] = (uint16_t)(entry & 0xFFFFu);
            }
        }
    } else {
        __half* out_p = reinterpret_cast<__half*>(dst_raw) + (size_t)vec_id * HEAD_DIM;
        if (!valid) {
            #pragma unroll
            for (int i = 0; i < EPT; ++i) out_p[d0 + i] = __float2half(0.0f);
            return;
        }
        #pragma unroll
        for (int i = 0; i < EPT; i += 2) {
            uint8_t eb = ex_p[i >> 1];
            out_p[d0 + i] = __float2half(decode_p12(sm_p[i], eb & 0xFu, base));
            out_p[d0 + i + 1] = __float2half(decode_p12(sm_p[i + 1], eb >> 4, base));
        }
        __syncwarp();
        if (meta.z > 0u && meta.y <= ring_cap && meta.z <= ring_cap - meta.y) {
            for (uint32_t ei = lane; ei < meta.z; ei += 32) {
                uint32_t entry = __ldg(esc_ring + meta.y + ei);
                uint32_t dim = entry >> 16;
                if (dim < (uint32_t)HEAD_DIM) out_p[dim] = __float2half(bf16_to_f32((uint16_t)(entry & 0xFFFFu)));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Cooperative-Decode FlashDecoding directly on inline kv_cache
// ---------------------------------------------------------------------------
template <int HEAD_DIM, int TILE_T, bool IO_BF16>
__global__ void p12_kv_decode_coop_inline_stage1_kernel(
    const void* __restrict__ q_raw,
    int64_t q_s0, int64_t q_s1,
    const uint8_t* __restrict__ k_cache,
    int64_t k_blk_bytes, int64_t k_slot_bytes, int64_t k_head_bytes,
    const uint32_t* __restrict__ k_esc_ring,
    const uint8_t* __restrict__ v_cache,
    int64_t v_blk_bytes, int64_t v_slot_bytes, int64_t v_head_bytes,
    const uint32_t* __restrict__ v_esc_ring,
    uint32_t ring_cap,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ part_out,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int64_t bt_stride,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int sliding_window,
    int q_len,
    float scale,
    float softcap
) {
    constexpr int EPT = HEAD_DIM / 32;
    constexpr int WPT = EPT / 4;

    const int flat_q = blockIdx.x;
    const int seq_idx = (q_len == 1) ? flat_q : (flat_q / q_len);
    const int q_pos = (q_len == 1) ? 0 : (flat_q - seq_idx * q_len);
    const int kv_head = blockIdx.y;
    const int split_idx = blockIdx.z;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const bool active_q = (warp < gqa_ratio);
    const int q_head = kv_head * gqa_ratio + warp;

    const int full_seq_len = seq_lens[seq_idx];
    const int eff_seq_len = (q_len == 1) ? full_seq_len : (full_seq_len - (q_len - 1 - q_pos));
    const int start_tok = (sliding_window > 0 && eff_seq_len > sliding_window)
                              ? (eff_seq_len - sliding_window)
                              : 0;
    const int eff_len = eff_seq_len - start_tok;
    const int per_split = (eff_len + num_splits - 1) / num_splits;
    const int t_begin = start_tok + split_idx * per_split;
    const int t_end = min(eff_seq_len, t_begin + per_split);

    const int64_t meta_idx = ((int64_t)flat_q * num_q_heads + q_head) * num_splits + split_idx;
    if (t_begin >= t_end) {
        if (active_q && lane == 0) {
            part_max[meta_idx] = -INFINITY;
            part_sum[meta_idx] = 0.0f;
        }
        p12_pdl_trigger();
        return;
    }

    extern __shared__ uint16_t smem_kv[];
    uint16_t* s_k = smem_kv;
    uint16_t* s_v = smem_kv + TILE_T * HEAD_DIM;

    float q_reg[EPT];
    const int d0 = lane * EPT;
    if (active_q) {
        const int64_t q_off = (int64_t)flat_q * q_s0 + (int64_t)q_head * q_s1 + d0;
        if constexpr (IO_BF16) {
            const uint16_t* qp = reinterpret_cast<const uint16_t*>(q_raw) + q_off;
            #pragma unroll
            for (int i = 0; i < EPT; ++i) q_reg[i] = bf16_to_f32(qp[i]) * scale;
        } else {
            const __half* qp = reinterpret_cast<const __half*>(q_raw) + q_off;
            #pragma unroll
            for (int i = 0; i < EPT; ++i) q_reg[i] = __half2float(qp[i]) * scale;
        }
    }

    float acc[EPT];
    #pragma unroll
    for (int i = 0; i < EPT; ++i) acc[i] = 0.0f;
    float m_val = -INFINITY;
    float l_val = 0.0f;

    const int32_t* bt_row = block_table + (int64_t)seq_idx * bt_stride;

    for (int t0 = t_begin; t0 < t_end; t0 += TILE_T) {
        const int n_tok = min(TILE_T, t_end - t0);

        for (int ti = warp; ti < n_tok; ti += n_warps) {
            int t = t0 + ti;
            int blk = t / block_size;
            int off = t - blk * block_size;
            int pblk = bt_row[blk];

            // --- Decode K ---
            const uint8_t* kvp = k_cache + (int64_t)pblk * k_blk_bytes + (int64_t)off * k_slot_bytes + (int64_t)kv_head * k_head_bytes;
            const uint4 km = p12_ld_stream_u4(reinterpret_cast<const uint4*>(kvp + HEAD_DIM + (HEAD_DIM >> 1)));
            const uint32_t kb = km.x;
            const uint8_t* ksm_p = kvp + d0;
            const uint8_t* kex_p = kvp + HEAD_DIM + (d0 >> 1);
            uint16_t* sk_out = s_k + ti * HEAD_DIM + d0;
            if constexpr (WPT == 1) {
                uint32_t sb = p12_ld_stream_u32(reinterpret_cast<const uint32_t*>(ksm_p));
                uint32_t eb = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(kex_p));
                sk_out[0] = decode_p12_smem<IO_BF16>(sb & 0xFFu, eb & 0xFu, kb);
                sk_out[1] = decode_p12_smem<IO_BF16>((sb >> 8) & 0xFFu, (eb >> 4) & 0xFu, kb);
                sk_out[2] = decode_p12_smem<IO_BF16>((sb >> 16) & 0xFFu, (eb >> 8) & 0xFu, kb);
                sk_out[3] = decode_p12_smem<IO_BF16>((sb >> 24) & 0xFFu, (eb >> 12) & 0xFu, kb);
            } else if constexpr (WPT == 2) {
                uint2 v2 = p12_ld_stream_u2(reinterpret_cast<const uint2*>(ksm_p));
                uint32_t e4 = p12_ld_stream_u32(reinterpret_cast<const uint32_t*>(kex_p));
                uint32_t sbs[2] = {v2.x, v2.y};
                uint32_t ebs[2] = {e4 & 0xFFFFu, e4 >> 16};
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    sk_out[4*w+0] = decode_p12_smem<IO_BF16>(sbs[w] & 0xFFu, ebs[w] & 0xFu, kb);
                    sk_out[4*w+1] = decode_p12_smem<IO_BF16>((sbs[w] >> 8) & 0xFFu, (ebs[w] >> 4) & 0xFu, kb);
                    sk_out[4*w+2] = decode_p12_smem<IO_BF16>((sbs[w] >> 16) & 0xFFu, (ebs[w] >> 8) & 0xFu, kb);
                    sk_out[4*w+3] = decode_p12_smem<IO_BF16>((sbs[w] >> 24) & 0xFFu, (ebs[w] >> 12) & 0xFu, kb);
                }
            } else {
                uint4 v4 = p12_ld_stream_u4(reinterpret_cast<const uint4*>(ksm_p));
                uint2 e8 = p12_ld_stream_u2(reinterpret_cast<const uint2*>(kex_p));
                uint32_t sbs[4] = {v4.x, v4.y, v4.z, v4.w};
                uint32_t ebs[4] = {e8.x & 0xFFFFu, e8.x >> 16, e8.y & 0xFFFFu, e8.y >> 16};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    sk_out[4*w+0] = decode_p12_smem<IO_BF16>(sbs[w] & 0xFFu, ebs[w] & 0xFu, kb);
                    sk_out[4*w+1] = decode_p12_smem<IO_BF16>((sbs[w] >> 8) & 0xFFu, (ebs[w] >> 4) & 0xFu, kb);
                    sk_out[4*w+2] = decode_p12_smem<IO_BF16>((sbs[w] >> 16) & 0xFFu, (ebs[w] >> 8) & 0xFu, kb);
                    sk_out[4*w+3] = decode_p12_smem<IO_BF16>((sbs[w] >> 24) & 0xFFu, (ebs[w] >> 12) & 0xFu, kb);
                }
            }
            if (km.w != P12_KV_MAGIC) {
                #pragma unroll
                for (int i = 0; i < EPT; ++i) sk_out[i] = (uint16_t)0;
            } else if (km.z > 0u && km.y <= ring_cap && km.z <= ring_cap - km.y) {
                __syncwarp();
                for (uint32_t ei = lane; ei < km.z; ei += 32) {
                    uint32_t entry = __ldg(k_esc_ring + km.y + ei);
                    uint32_t dim = entry >> 16;
                    if (dim < (uint32_t)HEAD_DIM) s_k[ti * HEAD_DIM + dim] = bf16_u16_to_smem<IO_BF16>((uint16_t)(entry & 0xFFFFu));
                }
            }

            // --- Decode V ---
            const uint8_t* vvp = v_cache + (int64_t)pblk * v_blk_bytes + (int64_t)off * v_slot_bytes + (int64_t)kv_head * v_head_bytes;
            const uint4 vm = p12_ld_stream_u4(reinterpret_cast<const uint4*>(vvp + HEAD_DIM + (HEAD_DIM >> 1)));
            const uint32_t vb = vm.x;
            const uint8_t* vsm_p = vvp + d0;
            const uint8_t* vex_p = vvp + HEAD_DIM + (d0 >> 1);
            uint16_t* sv_out = s_v + ti * HEAD_DIM + d0;
            if constexpr (WPT == 1) {
                uint32_t sb = p12_ld_stream_u32(reinterpret_cast<const uint32_t*>(vsm_p));
                uint32_t eb = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(vex_p));
                sv_out[0] = decode_p12_smem<IO_BF16>(sb & 0xFFu, eb & 0xFu, vb);
                sv_out[1] = decode_p12_smem<IO_BF16>((sb >> 8) & 0xFFu, (eb >> 4) & 0xFu, vb);
                sv_out[2] = decode_p12_smem<IO_BF16>((sb >> 16) & 0xFFu, (eb >> 8) & 0xFu, vb);
                sv_out[3] = decode_p12_smem<IO_BF16>((sb >> 24) & 0xFFu, (eb >> 12) & 0xFu, vb);
            } else if constexpr (WPT == 2) {
                uint2 v2 = p12_ld_stream_u2(reinterpret_cast<const uint2*>(vsm_p));
                uint32_t e4 = p12_ld_stream_u32(reinterpret_cast<const uint32_t*>(vex_p));
                uint32_t sbs[2] = {v2.x, v2.y};
                uint32_t ebs[2] = {e4 & 0xFFFFu, e4 >> 16};
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    sv_out[4*w+0] = decode_p12_smem<IO_BF16>(sbs[w] & 0xFFu, ebs[w] & 0xFu, vb);
                    sv_out[4*w+1] = decode_p12_smem<IO_BF16>((sbs[w] >> 8) & 0xFFu, (ebs[w] >> 4) & 0xFu, vb);
                    sv_out[4*w+2] = decode_p12_smem<IO_BF16>((sbs[w] >> 16) & 0xFFu, (ebs[w] >> 8) & 0xFu, vb);
                    sv_out[4*w+3] = decode_p12_smem<IO_BF16>((sbs[w] >> 24) & 0xFFu, (ebs[w] >> 12) & 0xFu, vb);
                }
            } else {
                uint4 v4 = p12_ld_stream_u4(reinterpret_cast<const uint4*>(vsm_p));
                uint2 e8 = p12_ld_stream_u2(reinterpret_cast<const uint2*>(vex_p));
                uint32_t sbs[4] = {v4.x, v4.y, v4.z, v4.w};
                uint32_t ebs[4] = {e8.x & 0xFFFFu, e8.x >> 16, e8.y & 0xFFFFu, e8.y >> 16};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    sv_out[4*w+0] = decode_p12_smem<IO_BF16>(sbs[w] & 0xFFu, ebs[w] & 0xFu, vb);
                    sv_out[4*w+1] = decode_p12_smem<IO_BF16>((sbs[w] >> 8) & 0xFFu, (ebs[w] >> 4) & 0xFu, vb);
                    sv_out[4*w+2] = decode_p12_smem<IO_BF16>((sbs[w] >> 16) & 0xFFu, (ebs[w] >> 8) & 0xFu, vb);
                    sv_out[4*w+3] = decode_p12_smem<IO_BF16>((sbs[w] >> 24) & 0xFFu, (ebs[w] >> 12) & 0xFu, vb);
                }
            }
            if (vm.w != P12_KV_MAGIC) {
                #pragma unroll
                for (int i = 0; i < EPT; ++i) sv_out[i] = (uint16_t)0;
            } else if (vm.z > 0u && vm.y <= ring_cap && vm.z <= ring_cap - vm.y) {
                __syncwarp();
                for (uint32_t ei = lane; ei < vm.z; ei += 32) {
                    uint32_t entry = __ldg(v_esc_ring + vm.y + ei);
                    uint32_t dim = entry >> 16;
                    if (dim < (uint32_t)HEAD_DIM) s_v[ti * HEAD_DIM + dim] = bf16_u16_to_smem<IO_BF16>((uint16_t)(entry & 0xFFFFu));
                }
            }
        }
        __syncthreads();

        if (active_q) {
            for (int ti = 0; ti < n_tok; ++ti) {
                float dot = 0.0f;
                if constexpr (IO_BF16) {
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(s_k + ti * HEAD_DIM + d0);
                    #pragma unroll
                    for (int i = 0; i < EPT / 2; ++i) {
                        uint32_t pair = kp[i];
                        dot = fmaf(q_reg[2 * i], bf16_to_f32((uint16_t)(pair & 0xFFFFu)), dot);
                        dot = fmaf(q_reg[2 * i + 1], bf16_to_f32((uint16_t)(pair >> 16)), dot);
                    }
                } else {
                    const __half2* kh2 = reinterpret_cast<const __half2*>(s_k + ti * HEAD_DIM + d0);
                    #pragma unroll
                    for (int i = 0; i < EPT / 2; ++i) {
                        float2 kf = __half22float2(kh2[i]);
                        dot = fmaf(q_reg[2 * i], kf.x, dot);
                        dot = fmaf(q_reg[2 * i + 1], kf.y, dot);
                    }
                }
                float qk = warp_sum(dot);
                if (softcap > 0.0f) qk = softcap * tanhf(qk / softcap);
                float m_new = fmaxf(m_val, qk);
                float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
                float p = expf(qk - m_new);
                l_val = l_val * alpha + p;
                m_val = m_new;

                if constexpr (IO_BF16) {
                    const uint32_t* vp = reinterpret_cast<const uint32_t*>(s_v + ti * HEAD_DIM + d0);
                    #pragma unroll
                    for (int i = 0; i < EPT / 2; ++i) {
                        uint32_t pair = vp[i];
                        acc[2 * i] = fmaf(p, bf16_to_f32((uint16_t)(pair & 0xFFFFu)), acc[2 * i] * alpha);
                        acc[2 * i + 1] = fmaf(p, bf16_to_f32((uint16_t)(pair >> 16)), acc[2 * i + 1] * alpha);
                    }
                } else {
                    const __half2* vh2 = reinterpret_cast<const __half2*>(s_v + ti * HEAD_DIM + d0);
                    #pragma unroll
                    for (int i = 0; i < EPT / 2; ++i) {
                        float2 vf = __half22float2(vh2[i]);
                        acc[2 * i] = fmaf(p, vf.x, acc[2 * i] * alpha);
                        acc[2 * i + 1] = fmaf(p, vf.y, acc[2 * i + 1] * alpha);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (active_q) {
        float* out_p = part_out + meta_idx * HEAD_DIM + d0;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) out_p[i] = acc[i];
        if (lane == 0) {
            part_max[meta_idx] = m_val;
            part_sum[meta_idx] = l_val;
        }
    }
    p12_pdl_trigger();
}


// 3b. Shared-KV Multi-Query Cooperative FlashDecoding on inline p12-KV
//    grid = (num_seqs * num_q_chunks, num_kv_heads, num_splits)
//    block = (n_warps * 32), where n_warps = min(16, max(4, gqa * q_chunk_len))
//    Each warp handles 1 (q_pos_in_chunk, q_head) pair (when gqa * q_chunk <= 16)
//    OR loops over Q_PER_WARP = (q_chunk + q_warp_groups - 1) / q_warp_groups!
//    For Qwen3.8 MTP3 (gqa=8, q_len=4): 16 warps (512 threads), Q_PER_WARP=2 ->
//    ALL 4 query tokens x 8 GQA heads share 1 SINGLE HBM read & p12 decode!
// ---------------------------------------------------------------------------
template <int HEAD_DIM, int TILE_T, int Q_PER_WARP, bool IO_BF16>
__global__ void p12_kv_decode_mq_stage1_kernel(
    const void* __restrict__ q_raw,
    int64_t q_s0, int64_t q_s1,
    const uint8_t* __restrict__ k_cache,
    int64_t k_blk_bytes, int64_t k_slot_bytes, int64_t k_head_bytes,
    const uint32_t* __restrict__ k_esc_ring,
    const uint8_t* __restrict__ v_cache,
    int64_t v_blk_bytes, int64_t v_slot_bytes, int64_t v_head_bytes,
    const uint32_t* __restrict__ v_esc_ring,
    uint32_t ring_cap,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ part_out,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int64_t bt_stride,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int sliding_window,
    int q_len,
    int q_chunk_size,
    int num_q_chunks,
    float scale,
    float softcap
) {
    constexpr int EPT = HEAD_DIM / 32;
    constexpr int WPT = EPT / 4;

    const int seq_idx = blockIdx.x / num_q_chunks;
    const int q_chunk_idx = blockIdx.x - seq_idx * num_q_chunks;
    const int q_base = q_chunk_idx * q_chunk_size;
    const int kv_head = blockIdx.y;
    const int split_idx = blockIdx.z;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    const int gqa_ratio = num_q_heads / num_kv_heads;

    // Map warp -> (q_group, local_q_head)
    const int q_group = warp / gqa_ratio;
    const int local_qh = warp - q_group * gqa_ratio;
    const int q_head = kv_head * gqa_ratio + local_qh;
    const int n_q_groups = max(1, n_warps / gqa_ratio);
    const bool warp_has_q = (q_group < n_q_groups);

    const int full_seq_len = seq_lens[seq_idx];
    const int max_q_in_chunk = min(q_len - 1, q_base + q_chunk_size - 1);
    const int max_eff_seq_len = full_seq_len - (q_len - 1 - max_q_in_chunk);
    const int min_q_in_chunk = q_base;
    const int min_eff_seq_len = full_seq_len - (q_len - 1 - min_q_in_chunk);

    const int start_tok = (sliding_window > 0 && min_eff_seq_len > sliding_window)
                              ? (min_eff_seq_len - sliding_window)
                              : 0;
    const int eff_len = max_eff_seq_len - start_tok;
    const int per_split = (eff_len + num_splits - 1) / num_splits;
    const int t_begin = start_tok + split_idx * per_split;
    const int t_end = min(max_eff_seq_len, t_begin + per_split);

    // Precompute per-slot q_pos, eff_seq_len, start_tok_q, and active flag
    int my_q_pos[Q_PER_WARP];
    int my_eff_len[Q_PER_WARP];
    int my_start[Q_PER_WARP];
    bool my_active[Q_PER_WARP];

    #pragma unroll
    for (int qi = 0; qi < Q_PER_WARP; ++qi) {
        int qp = q_base + q_group * Q_PER_WARP + qi;
        bool act = warp_has_q && (qp < min(q_len, q_base + q_chunk_size));
        my_q_pos[qi] = qp;
        my_active[qi] = act;
        int el = act ? (full_seq_len - (q_len - 1 - qp)) : 0;
        my_eff_len[qi] = el;
        my_start[qi] = (sliding_window > 0 && el > sliding_window) ? (el - sliding_window) : 0;
    }

    if (t_begin >= t_end) {
        if (lane == 0) {
            #pragma unroll
            for (int qi = 0; qi < Q_PER_WARP; ++qi) {
                if (my_active[qi]) {
                    int flat_q = seq_idx * q_len + my_q_pos[qi];
                    int64_t midx = ((int64_t)flat_q * num_q_heads + q_head) * num_splits + split_idx;
                    part_max[midx] = -INFINITY;
                    part_sum[midx] = 0.0f;
                }
            }
        }
        return;
    }

    extern __shared__ uint16_t smem_kv[];
    uint16_t* s_k = smem_kv;
    uint16_t* s_v = smem_kv + TILE_T * HEAD_DIM;

    float q_reg[Q_PER_WARP][EPT];
    float acc[Q_PER_WARP][EPT];
    float m_val[Q_PER_WARP];
    float l_val[Q_PER_WARP];
    const int d0 = lane * EPT;

    #pragma unroll
    for (int qi = 0; qi < Q_PER_WARP; ++qi) {
        m_val[qi] = -INFINITY;
        l_val[qi] = 0.0f;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) acc[qi][i] = 0.0f;
        if (my_active[qi]) {
            int flat_q = seq_idx * q_len + my_q_pos[qi];
            int64_t q_off = (int64_t)flat_q * q_s0 + (int64_t)q_head * q_s1 + d0;
            if constexpr (IO_BF16) {
                const uint16_t* qp = reinterpret_cast<const uint16_t*>(q_raw) + q_off;
                #pragma unroll
                for (int i = 0; i < EPT; ++i) q_reg[qi][i] = bf16_to_f32(qp[i]) * scale;
            } else {
                const __half* qp = reinterpret_cast<const __half*>(q_raw) + q_off;
                #pragma unroll
                for (int i = 0; i < EPT; ++i) q_reg[qi][i] = __half2float(qp[i]) * scale;
            }
        }
    }

    const int32_t* bt_row = block_table + (int64_t)seq_idx * bt_stride;

    for (int t0 = t_begin; t0 < t_end; t0 += TILE_T) {
        const int n_tok = min(TILE_T, t_end - t0);

        // Phase A: ALL warps cooperate to decode TILE_T tokens ONCE into shared memory
        for (int ti = warp; ti < n_tok; ti += n_warps) {
            int t = t0 + ti;
            int blk = t / block_size;
            int off = t - blk * block_size;
            int pblk = bt_row[blk];

            const uint8_t* kvp = k_cache + (int64_t)pblk * k_blk_bytes + (int64_t)off * k_slot_bytes + (int64_t)kv_head * k_head_bytes;
            const uint4 km = p12_ld_stream_u4(reinterpret_cast<const uint4*>(kvp + HEAD_DIM + (HEAD_DIM >> 1)));
            const uint32_t kb = km.x;
            const uint8_t* ksm_p = kvp + d0;
            const uint8_t* kex_p = kvp + HEAD_DIM + (d0 >> 1);
            uint16_t* sk_out = s_k + ti * HEAD_DIM + d0;
            {
                if constexpr (WPT == 1) {
                    uint32_t sb = p12_ld_stream_u32(reinterpret_cast<const uint32_t*>(ksm_p));
                    uint32_t eb = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(kex_p));
                    sk_out[0] = decode_p12_smem<IO_BF16>(sb & 0xFFu, eb & 0xFu, kb);
                    sk_out[1] = decode_p12_smem<IO_BF16>((sb >> 8) & 0xFFu, (eb >> 4) & 0xFu, kb);
                    sk_out[2] = decode_p12_smem<IO_BF16>((sb >> 16) & 0xFFu, (eb >> 8) & 0xFu, kb);
                    sk_out[3] = decode_p12_smem<IO_BF16>((sb >> 24) & 0xFFu, (eb >> 12) & 0xFu, kb);
                } else if constexpr (WPT == 2) {
                    uint2 v2 = p12_ld_stream_u2(reinterpret_cast<const uint2*>(ksm_p));
                    uint32_t e4 = p12_ld_stream_u32(reinterpret_cast<const uint32_t*>(kex_p));
                    uint32_t sbs[2] = {v2.x, v2.y};
                    uint32_t ebs[2] = {e4 & 0xFFFFu, e4 >> 16};
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        sk_out[4*w+0] = decode_p12_smem<IO_BF16>(sbs[w] & 0xFFu, ebs[w] & 0xFu, kb);
                        sk_out[4*w+1] = decode_p12_smem<IO_BF16>((sbs[w] >> 8) & 0xFFu, (ebs[w] >> 4) & 0xFu, kb);
                        sk_out[4*w+2] = decode_p12_smem<IO_BF16>((sbs[w] >> 16) & 0xFFu, (ebs[w] >> 8) & 0xFu, kb);
                        sk_out[4*w+3] = decode_p12_smem<IO_BF16>((sbs[w] >> 24) & 0xFFu, (ebs[w] >> 12) & 0xFu, kb);
                    }
                } else {
                    uint4 v4 = p12_ld_stream_u4(reinterpret_cast<const uint4*>(ksm_p));
                    uint2 e8 = p12_ld_stream_u2(reinterpret_cast<const uint2*>(kex_p));
                    uint32_t sbs[4] = {v4.x, v4.y, v4.z, v4.w};
                    uint32_t ebs[4] = {e8.x & 0xFFFFu, e8.x >> 16, e8.y & 0xFFFFu, e8.y >> 16};
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        sk_out[4*w+0] = decode_p12_smem<IO_BF16>(sbs[w] & 0xFFu, ebs[w] & 0xFu, kb);
                        sk_out[4*w+1] = decode_p12_smem<IO_BF16>((sbs[w] >> 8) & 0xFFu, (ebs[w] >> 4) & 0xFu, kb);
                        sk_out[4*w+2] = decode_p12_smem<IO_BF16>((sbs[w] >> 16) & 0xFFu, (ebs[w] >> 8) & 0xFu, kb);
                        sk_out[4*w+3] = decode_p12_smem<IO_BF16>((sbs[w] >> 24) & 0xFFu, (ebs[w] >> 12) & 0xFu, kb);
                    }
                }
                if (km.w != P12_KV_MAGIC) {
                    #pragma unroll
                    for (int i = 0; i < EPT; ++i) sk_out[i] = (uint16_t)0;
                } else if (km.z > 0u && km.y <= ring_cap && km.z <= ring_cap - km.y) {
                    __syncwarp();
                    for (uint32_t ei = lane; ei < km.z; ei += 32) {
                        uint32_t entry = __ldg(k_esc_ring + km.y + ei);
                        uint32_t dim = entry >> 16;
                        if (dim < (uint32_t)HEAD_DIM) s_k[ti * HEAD_DIM + dim] = bf16_u16_to_smem<IO_BF16>((uint16_t)(entry & 0xFFFFu));
                    }
                }
            }

            const uint8_t* vvp = v_cache + (int64_t)pblk * v_blk_bytes + (int64_t)off * v_slot_bytes + (int64_t)kv_head * v_head_bytes;
            const uint4 vm = p12_ld_stream_u4(reinterpret_cast<const uint4*>(vvp + HEAD_DIM + (HEAD_DIM >> 1)));
            const uint32_t vb = vm.x;
            const uint8_t* vsm_p = vvp + d0;
            const uint8_t* vex_p = vvp + HEAD_DIM + (d0 >> 1);
            uint16_t* sv_out = s_v + ti * HEAD_DIM + d0;
            {
                if constexpr (WPT == 1) {
                    uint32_t sb = p12_ld_stream_u32(reinterpret_cast<const uint32_t*>(vsm_p));
                    uint32_t eb = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(vex_p));
                    sv_out[0] = decode_p12_smem<IO_BF16>(sb & 0xFFu, eb & 0xFu, vb);
                    sv_out[1] = decode_p12_smem<IO_BF16>((sb >> 8) & 0xFFu, (eb >> 4) & 0xFu, vb);
                    sv_out[2] = decode_p12_smem<IO_BF16>((sb >> 16) & 0xFFu, (eb >> 8) & 0xFu, vb);
                    sv_out[3] = decode_p12_smem<IO_BF16>((sb >> 24) & 0xFFu, (eb >> 12) & 0xFu, vb);
                } else if constexpr (WPT == 2) {
                    uint2 v2 = p12_ld_stream_u2(reinterpret_cast<const uint2*>(vsm_p));
                    uint32_t e4 = p12_ld_stream_u32(reinterpret_cast<const uint32_t*>(vex_p));
                    uint32_t sbs[2] = {v2.x, v2.y};
                    uint32_t ebs[2] = {e4 & 0xFFFFu, e4 >> 16};
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        sv_out[4*w+0] = decode_p12_smem<IO_BF16>(sbs[w] & 0xFFu, ebs[w] & 0xFu, vb);
                        sv_out[4*w+1] = decode_p12_smem<IO_BF16>((sbs[w] >> 8) & 0xFFu, (ebs[w] >> 4) & 0xFu, vb);
                        sv_out[4*w+2] = decode_p12_smem<IO_BF16>((sbs[w] >> 16) & 0xFFu, (ebs[w] >> 8) & 0xFu, vb);
                        sv_out[4*w+3] = decode_p12_smem<IO_BF16>((sbs[w] >> 24) & 0xFFu, (ebs[w] >> 12) & 0xFu, vb);
                    }
                } else {
                    uint4 v4 = p12_ld_stream_u4(reinterpret_cast<const uint4*>(vsm_p));
                    uint2 e8 = p12_ld_stream_u2(reinterpret_cast<const uint2*>(vex_p));
                    uint32_t sbs[4] = {v4.x, v4.y, v4.z, v4.w};
                    uint32_t ebs[4] = {e8.x & 0xFFFFu, e8.x >> 16, e8.y & 0xFFFFu, e8.y >> 16};
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        sv_out[4*w+0] = decode_p12_smem<IO_BF16>(sbs[w] & 0xFFu, ebs[w] & 0xFu, vb);
                        sv_out[4*w+1] = decode_p12_smem<IO_BF16>((sbs[w] >> 8) & 0xFFu, (ebs[w] >> 4) & 0xFu, vb);
                        sv_out[4*w+2] = decode_p12_smem<IO_BF16>((sbs[w] >> 16) & 0xFFu, (ebs[w] >> 8) & 0xFu, vb);
                        sv_out[4*w+3] = decode_p12_smem<IO_BF16>((sbs[w] >> 24) & 0xFFu, (ebs[w] >> 12) & 0xFu, vb);
                    }
                }
                if (vm.w != P12_KV_MAGIC) {
                    #pragma unroll
                    for (int i = 0; i < EPT; ++i) sv_out[i] = (uint16_t)0;
                } else if (vm.z > 0u && vm.y <= ring_cap && vm.z <= ring_cap - vm.y) {
                    __syncwarp();
                    for (uint32_t ei = lane; ei < vm.z; ei += 32) {
                        uint32_t entry = __ldg(v_esc_ring + vm.y + ei);
                        uint32_t dim = entry >> 16;
                        if (dim < (uint32_t)HEAD_DIM) s_v[ti * HEAD_DIM + dim] = bf16_u16_to_smem<IO_BF16>((uint16_t)(entry & 0xFFFFu));
                    }
                }
            }
        }
        __syncthreads();

        // Phase B: Compute QK + online softmax + PV from shared memory
        if (warp_has_q) {
            if constexpr (Q_PER_WARP == 1) {
                if (my_active[0]) {
                    const int s0 = my_start[0];
                    const int e0 = my_eff_len[0];
                    for (int ti = 0; ti < n_tok; ++ti) {
                        int t = t0 + ti;
                        if (t < s0 || t >= e0) continue;
                        float dot = 0.0f;
                        if constexpr (IO_BF16) {
                            const uint32_t* kp = reinterpret_cast<const uint32_t*>(s_k + ti * HEAD_DIM + d0);
                            #pragma unroll
                            for (int i = 0; i < EPT / 2; ++i) {
                                uint32_t pair = kp[i];
                                dot = fmaf(q_reg[0][2 * i], bf16_to_f32((uint16_t)(pair & 0xFFFFu)), dot);
                                dot = fmaf(q_reg[0][2 * i + 1], bf16_to_f32((uint16_t)(pair >> 16)), dot);
                            }
                        } else {
                            const __half2* kh2 = reinterpret_cast<const __half2*>(s_k + ti * HEAD_DIM + d0);
                            #pragma unroll
                            for (int i = 0; i < EPT / 2; ++i) {
                                float2 kf = __half22float2(kh2[i]);
                                dot = fmaf(q_reg[0][2 * i], kf.x, dot);
                                dot = fmaf(q_reg[0][2 * i + 1], kf.y, dot);
                            }
                        }
                        float qk = warp_sum(dot);
                        if (softcap > 0.0f) qk = softcap * tanhf(qk / softcap);
                        float m_new = fmaxf(m_val[0], qk);
                        float alpha = (m_val[0] == -INFINITY) ? 0.0f : expf(m_val[0] - m_new);
                        float p = expf(qk - m_new);
                        l_val[0] = l_val[0] * alpha + p;
                        m_val[0] = m_new;
                        if constexpr (IO_BF16) {
                            const uint32_t* vp = reinterpret_cast<const uint32_t*>(s_v + ti * HEAD_DIM + d0);
                            #pragma unroll
                            for (int i = 0; i < EPT / 2; ++i) {
                                uint32_t pair = vp[i];
                                acc[0][2 * i] = fmaf(p, bf16_to_f32((uint16_t)(pair & 0xFFFFu)), acc[0][2 * i] * alpha);
                                acc[0][2 * i + 1] = fmaf(p, bf16_to_f32((uint16_t)(pair >> 16)), acc[0][2 * i + 1] * alpha);
                            }
                        } else {
                            const __half2* vh2 = reinterpret_cast<const __half2*>(s_v + ti * HEAD_DIM + d0);
                            #pragma unroll
                            for (int i = 0; i < EPT / 2; ++i) {
                                float2 vf = __half22float2(vh2[i]);
                                acc[0][2 * i] = fmaf(p, vf.x, acc[0][2 * i] * alpha);
                                acc[0][2 * i + 1] = fmaf(p, vf.y, acc[0][2 * i + 1] * alpha);
                            }
                        }
                    }
                }
            } else {
                for (int ti = 0; ti < n_tok; ++ti) {
                    int t = t0 + ti;
                    float kf_reg[EPT];
                    float vf_reg[EPT];
                    if constexpr (IO_BF16) {
                        const uint32_t* kp = reinterpret_cast<const uint32_t*>(s_k + ti * HEAD_DIM + d0);
                        const uint32_t* vp = reinterpret_cast<const uint32_t*>(s_v + ti * HEAD_DIM + d0);
                        #pragma unroll
                        for (int i = 0; i < EPT / 2; ++i) {
                            uint32_t kpair = kp[i];
                            kf_reg[2 * i] = bf16_to_f32((uint16_t)(kpair & 0xFFFFu));
                            kf_reg[2 * i + 1] = bf16_to_f32((uint16_t)(kpair >> 16));
                            uint32_t vpair = vp[i];
                            vf_reg[2 * i] = bf16_to_f32((uint16_t)(vpair & 0xFFFFu));
                            vf_reg[2 * i + 1] = bf16_to_f32((uint16_t)(vpair >> 16));
                        }
                    } else {
                        const __half2* kh2 = reinterpret_cast<const __half2*>(s_k + ti * HEAD_DIM + d0);
                        const __half2* vh2 = reinterpret_cast<const __half2*>(s_v + ti * HEAD_DIM + d0);
                        #pragma unroll
                        for (int i = 0; i < EPT / 2; ++i) {
                            float2 kf = __half22float2(kh2[i]);
                            kf_reg[2 * i] = kf.x;
                            kf_reg[2 * i + 1] = kf.y;
                            float2 vf = __half22float2(vh2[i]);
                            vf_reg[2 * i] = vf.x;
                            vf_reg[2 * i + 1] = vf.y;
                        }
                    }
                    #pragma unroll
                    for (int qi = 0; qi < Q_PER_WARP; ++qi) {
                        if (!my_active[qi] || t < my_start[qi] || t >= my_eff_len[qi]) continue;
                        float dot = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < EPT; ++i) dot = fmaf(q_reg[qi][i], kf_reg[i], dot);
                        float qk = warp_sum(dot);
                        if (softcap > 0.0f) qk = softcap * tanhf(qk / softcap);
                        float m_new = fmaxf(m_val[qi], qk);
                        float alpha = (m_val[qi] == -INFINITY) ? 0.0f : expf(m_val[qi] - m_new);
                        float p = expf(qk - m_new);
                        l_val[qi] = l_val[qi] * alpha + p;
                        m_val[qi] = m_new;
                        #pragma unroll
                        for (int i = 0; i < EPT; ++i) acc[qi][i] = fmaf(p, vf_reg[i], acc[qi][i] * alpha);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int qi = 0; qi < Q_PER_WARP; ++qi) {
        if (my_active[qi]) {
            int flat_q = seq_idx * q_len + my_q_pos[qi];
            int64_t midx = ((int64_t)flat_q * num_q_heads + q_head) * num_splits + split_idx;
            float* out_p = part_out + midx * HEAD_DIM + d0;
            #pragma unroll
            for (int i = 0; i < EPT; ++i) out_p[i] = acc[qi][i];
            if (lane == 0) {
                part_max[midx] = m_val[qi];
                part_sum[midx] = l_val[qi];
            }
        }
    }
    p12_pdl_trigger();
}

template <int HEAD_DIM, bool IO_BF16>
__global__ void __launch_bounds__(HEAD_DIM, 2) p12_kv_decode_stage2_kernel(
    const float* __restrict__ part_out,
    const float* __restrict__ part_max,
    const float* __restrict__ part_sum,
    void* __restrict__ out_raw,
    int64_t o_s0, int64_t o_s1,
    int num_q_heads,
    int num_splits
) {
    const int flat_q = blockIdx.x;
    const int q_head = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= HEAD_DIM) return;
    const int64_t base_idx = ((int64_t)flat_q * num_q_heads + q_head) * num_splits;
    p12_pdl_wait();
    float m_global = -INFINITY;
    for (int s = 0; s < num_splits; ++s) m_global = fmaxf(m_global, p12_ld_ca_f32(part_max + base_idx + s));
    float l_global = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ms = p12_ld_ca_f32(part_max + base_idx + s);
        if (ms == -INFINITY) continue;
        float w = expf(ms - m_global);
        l_global += p12_ld_ca_f32(part_sum + base_idx + s) * w;
        acc += p12_ld_ca_f32(part_out + (base_idx + s) * HEAD_DIM + d) * w;
    }
    float res = (l_global > 0.0f) ? (acc / l_global) : 0.0f;
    const int64_t out_off = (int64_t)flat_q * o_s0 + (int64_t)q_head * o_s1 + d;
    if constexpr (IO_BF16) reinterpret_cast<uint16_t*>(out_raw)[out_off] = f32_to_bf16_rn(res);
    else reinterpret_cast<__half*>(out_raw)[out_off] = __float2half(res);
}

extern "C" {

int p12_kv_pack_inline(
    const void* src, int64_t src_s0, int64_t src_s1,
    const void* slot_mapping,
    void* dst_cache, int64_t dst_blk_bytes, int64_t dst_slot_bytes, int64_t dst_head_bytes,
    void* esc_pool, void* esc_blk_cur, void* esc_drop, uint32_t esc_per_block,
    int num_tokens, int block_size, int num_kv_heads, int head_dim, int src_is_bf16, void* stream
) {
    int total_vecs = num_tokens * num_kv_heads;
    if (total_vecs <= 0) return 0;
    cudaStream_t st = (cudaStream_t)stream;
    int reset_blocks = (num_tokens + 255) / 256;
    p12_launch_pdl(p12_kv_reset_reused_blocks_kernel, dim3(reset_blocks), 256, 0, st,
        (const int64_t*)slot_mapping, (uint32_t*)esc_blk_cur,
        num_tokens, block_size, num_kv_heads);
#define LAUNCH_PACK(D, BF) p12_launch_pdl(p12_kv_pack_inline_kernel<D, BF>, dim3(total_vecs), 32, 0, st, \
    src, src_s0, src_s1, (const int64_t*)slot_mapping, (uint8_t*)dst_cache, \
    dst_blk_bytes, dst_slot_bytes, dst_head_bytes, \
    (uint32_t*)esc_pool, (uint32_t*)esc_blk_cur, (uint32_t*)esc_drop, \
    esc_per_block, block_size, num_kv_heads)
    if (src_is_bf16) {
        if (head_dim == 128) LAUNCH_PACK(128, true);
        else if (head_dim == 256) LAUNCH_PACK(256, true);
        else if (head_dim == 512) LAUNCH_PACK(512, true);
    } else {
        if (head_dim == 128) LAUNCH_PACK(128, false);
        else if (head_dim == 256) LAUNCH_PACK(256, false);
        else if (head_dim == 512) LAUNCH_PACK(512, false);
    }
#undef LAUNCH_PACK
    return p12_kv_check_launch("p12_kv_pack_inline");
}

int p12_kv_unpack_blocks_inline(
    const void* src_cache, int64_t src_blk_bytes, int64_t src_slot_bytes, int64_t src_head_bytes,
    const void* esc_ring, uint32_t ring_cap, const void* block_ids, void* dst,
    int num_blocks, int block_size, int num_kv_heads, int head_dim, int dst_is_bf16, void* stream
) {
    int total_vecs = num_blocks * block_size * num_kv_heads;
    if (total_vecs <= 0) return 0;
    cudaStream_t st = (cudaStream_t)stream;
#define LAUNCH_UNPACK(D, BF) p12_kv_unpack_blocks_inline_kernel<D, BF><<<total_vecs, 32, 0, st>>>( \
    (const uint8_t*)src_cache, src_blk_bytes, src_slot_bytes, src_head_bytes, \
    (const uint32_t*)esc_ring, ring_cap, (const int32_t*)block_ids, dst, block_size, num_kv_heads)
    if (dst_is_bf16) {
        if (head_dim == 128) LAUNCH_UNPACK(128, true);
        else if (head_dim == 256) LAUNCH_UNPACK(256, true);
        else if (head_dim == 512) LAUNCH_UNPACK(512, true);
    } else {
        if (head_dim == 128) LAUNCH_UNPACK(128, false);
        else if (head_dim == 256) LAUNCH_UNPACK(256, false);
        else if (head_dim == 512) LAUNCH_UNPACK(512, false);
    }
#undef LAUNCH_UNPACK
    return p12_kv_check_launch("p12_kv_unpack_blocks_inline");
}

int p12_kv_decode_coop_inline_launch(
    const void* q, int64_t q_s0, int64_t q_s1,
    const void* k_cache, int64_t k_blk_bytes, int64_t k_slot_bytes, int64_t k_head_bytes, const void* k_esc_ring,
    const void* v_cache, int64_t v_blk_bytes, int64_t v_slot_bytes, int64_t v_head_bytes, const void* v_esc_ring, uint32_t ring_cap,
    const void* block_table, const void* seq_lens,
    void* part_out, void* part_max, void* part_sum,
    void* out, int64_t o_s0, int64_t o_s1,
    int num_seqs, int q_len, int num_q_heads, int num_kv_heads, int head_dim,
    int block_size, int bt_stride, int num_splits, int sliding_window,
    float scale, float softcap, int io_bf16, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    const int gqa = num_q_heads / num_kv_heads;
    constexpr int TILE_T = 8;
    dim3 g2(num_seqs * q_len, num_q_heads);
    dim3 b2(head_dim);

    if (q_len == 1) {
        const int n_warps = max(4, gqa);
        dim3 g1(num_seqs, num_kv_heads, num_splits);
        dim3 b1(n_warps * 32);
        size_t smem = (size_t)2 * TILE_T * head_dim * sizeof(__half);
#define LAUNCH_Q1(D, BF) do { \
    p12_launch_pdl(p12_kv_decode_coop_inline_stage1_kernel<D, TILE_T, BF>, g1, b1, smem, st, \
        q, q_s0, q_s1, \
        (const uint8_t*)k_cache, k_blk_bytes, k_slot_bytes, k_head_bytes, (const uint32_t*)k_esc_ring, \
        (const uint8_t*)v_cache, v_blk_bytes, v_slot_bytes, v_head_bytes, (const uint32_t*)v_esc_ring, ring_cap, \
        (const int32_t*)block_table, (const int32_t*)seq_lens, \
        (float*)part_out, (float*)part_max, (float*)part_sum, \
        bt_stride, block_size, num_q_heads, num_kv_heads, num_splits, \
        sliding_window, 1, scale, softcap); \
    p12_launch_pdl(p12_kv_decode_stage2_kernel<D, BF>, g2, b2, 0, st, \
        (const float*)part_out, (const float*)part_max, (const float*)part_sum, \
        out, o_s0, o_s1, num_q_heads, num_splits); \
} while (0)
        if (io_bf16) {
            if (head_dim == 128) LAUNCH_Q1(128, true);
            else if (head_dim == 256) LAUNCH_Q1(256, true);
            else LAUNCH_Q1(512, true);
        } else {
            if (head_dim == 128) LAUNCH_Q1(128, false);
            else if (head_dim == 256) LAUNCH_Q1(256, false);
            else LAUNCH_Q1(512, false);
        }
#undef LAUNCH_Q1
        return p12_kv_check_launch("p12_kv_decode_q1");
    }

    const int max_warps_q1 = (head_dim == 512) ? 16 : 24;
    const int groups_q1 = max(1, max_warps_q1 / max(1, gqa));
    const int groups_q2 = max(1, 16 / max(1, gqa));
    const bool use_qpw2 = (head_dim <= 256 && q_len > groups_q1 && (groups_q2 * 2) > groups_q1);
    const int q_per_warp = use_qpw2 ? 2 : 1;
    const int max_groups = use_qpw2 ? groups_q2 : groups_q1;
    const int q_chunk_size = min(q_len, max_groups * q_per_warp);
    const int num_q_chunks = (q_len + q_chunk_size - 1) / q_chunk_size;
    const int n_q_groups = (q_chunk_size + q_per_warp - 1) / q_per_warp;
    const int n_warps = max(4, n_q_groups * gqa);

    dim3 g1(num_seqs * num_q_chunks, num_kv_heads, num_splits);
    dim3 b1(n_warps * 32);
    size_t smem = (size_t)2 * TILE_T * head_dim * sizeof(__half);

#define LAUNCH_MQ(D, QPW, BF) do { \
    p12_launch_pdl(p12_kv_decode_mq_stage1_kernel<D, TILE_T, QPW, BF>, g1, b1, smem, st, \
        q, q_s0, q_s1, \
        (const uint8_t*)k_cache, k_blk_bytes, k_slot_bytes, k_head_bytes, (const uint32_t*)k_esc_ring, \
        (const uint8_t*)v_cache, v_blk_bytes, v_slot_bytes, v_head_bytes, (const uint32_t*)v_esc_ring, ring_cap, \
        (const int32_t*)block_table, (const int32_t*)seq_lens, \
        (float*)part_out, (float*)part_max, (float*)part_sum, \
        bt_stride, block_size, num_q_heads, num_kv_heads, num_splits, \
        sliding_window, q_len, q_chunk_size, num_q_chunks, scale, softcap); \
    p12_launch_pdl(p12_kv_decode_stage2_kernel<D, BF>, g2, b2, 0, st, \
        (const float*)part_out, (const float*)part_max, (const float*)part_sum, \
        out, o_s0, o_s1, num_q_heads, num_splits); \
} while (0)

    if (io_bf16) {
        if (q_per_warp == 2) {
            if (head_dim == 128) LAUNCH_MQ(128, 2, true);
            else LAUNCH_MQ(256, 2, true);
        } else {
            if (head_dim == 128) LAUNCH_MQ(128, 1, true);
            else if (head_dim == 256) LAUNCH_MQ(256, 1, true);
            else LAUNCH_MQ(512, 1, true);
        }
    } else {
        if (q_per_warp == 2) {
            if (head_dim == 128) LAUNCH_MQ(128, 2, false);
            else LAUNCH_MQ(256, 2, false);
        } else {
            if (head_dim == 128) LAUNCH_MQ(128, 1, false);
            else if (head_dim == 256) LAUNCH_MQ(256, 1, false);
            else LAUNCH_MQ(512, 1, false);
        }
    }
#undef LAUNCH_MQ
    return p12_kv_check_launch("p12_kv_decode_mq");
}

} // extern "C"


// ============================================================================
// Sparse QSA 4-token-span GPU hot cache helpers (100% CPU-gathered, zero UVA)
// ============================================================================

__global__ void __launch_bounds__(128, 4) p12_qsa_span_scatter_kernel(
    const uint8_t* __restrict__ stage_k,
    const uint8_t* __restrict__ stage_v,
    uint8_t* __restrict__ hot_kv,
    const int32_t* __restrict__ dst_slots,
    int n_miss,
    int spans_per_block,
    size_t blk_bytes,
    size_t kv_plane_bytes,
    size_t span_bytes
) {
    int m = blockIdx.x;
    if (m >= n_miss) return;
    int slot = dst_slots[m];
    int blk = slot / spans_per_block;
    int off = slot % spans_per_block;
    uint8_t* dst_base = hot_kv + (size_t)blk * blk_bytes + (size_t)off * span_bytes;
    const uint8_t* src_k = stage_k + (size_t)m * span_bytes;
    const uint8_t* src_v = stage_v + (size_t)m * span_bytes;
    size_t n16 = span_bytes >> 4;
    const int4* sk4 = reinterpret_cast<const int4*>(src_k);
    const int4* sv4 = reinterpret_cast<const int4*>(src_v);
    int4* dk4 = reinterpret_cast<int4*>(dst_base);
    int4* dv4 = reinterpret_cast<int4*>(dst_base + kv_plane_bytes);
    for (size_t i = threadIdx.x; i < n16; i += blockDim.x) {
        dk4[i] = sk4[i];
        dv4[i] = sv4[i];
    }
}

__global__ void __launch_bounds__(128, 4) p12_qsa_span_copy_gpu_kernel(
    const uint8_t* __restrict__ gpu_kv,
    uint8_t* __restrict__ hot_kv,
    const int32_t* __restrict__ src_pspans,
    const int32_t* __restrict__ dst_slots,
    int n_miss,
    int spans_per_block,
    size_t blk_bytes,
    size_t kv_plane_bytes,
    size_t span_bytes
) {
    int m = blockIdx.x;
    if (m >= n_miss) return;
    int src_p = src_pspans[m];
    int src_blk = src_p / spans_per_block;
    int src_off = src_p % spans_per_block;
    int dst_s = dst_slots[m];
    int dst_blk = dst_s / spans_per_block;
    int dst_off = dst_s % spans_per_block;
    const uint8_t* src_base = gpu_kv + (size_t)src_blk * blk_bytes + (size_t)src_off * span_bytes;
    uint8_t* dst_base = hot_kv + (size_t)dst_blk * blk_bytes + (size_t)dst_off * span_bytes;
    size_t n16 = span_bytes >> 4;
    const int4* sk4 = reinterpret_cast<const int4*>(src_base);
    const int4* sv4 = reinterpret_cast<const int4*>(src_base + kv_plane_bytes);
    int4* dk4 = reinterpret_cast<int4*>(dst_base);
    int4* dv4 = reinterpret_cast<int4*>(dst_base + kv_plane_bytes);
    for (size_t i = threadIdx.x; i < n16; i += blockDim.x) {
        dk4[i] = sk4[i];
        dv4[i] = sv4[i];
    }
}

__global__ void __launch_bounds__(128, 4) p12_qsa_write_gpu_slots_kernel(
    const uint8_t* __restrict__ src_k,
    const uint8_t* __restrict__ src_v,
    uint8_t* __restrict__ gpu_kv,
    const int64_t* __restrict__ slots,
    int n_tok,
    int64_t gpu_slot_limit,
    int page_size,
    size_t blk_bytes,
    size_t kv_plane_bytes,
    size_t tok_bytes
) {
    int t = blockIdx.x;
    if (t >= n_tok) return;
    int64_t s = slots[t];
    if (s < 0 || s >= gpu_slot_limit) return;
    int64_t blk = s / page_size;
    int64_t off = s % page_size;
    uint8_t* dst = gpu_kv + (size_t)blk * blk_bytes + (size_t)off * tok_bytes;
    const uint8_t* sk = src_k + (size_t)t * tok_bytes;
    const uint8_t* sv = src_v + (size_t)t * tok_bytes;
    if ((tok_bytes & 15u) == 0u) {
        size_t n16 = tok_bytes >> 4;
        const int4* sk4 = reinterpret_cast<const int4*>(sk);
        const int4* sv4 = reinterpret_cast<const int4*>(sv);
        int4* dk4 = reinterpret_cast<int4*>(dst);
        int4* dv4 = reinterpret_cast<int4*>(dst + kv_plane_bytes);
        for (size_t i = threadIdx.x; i < n16; i += blockDim.x) {
            dk4[i] = sk4[i];
            dv4[i] = sv4[i];
        }
    } else {
        for (size_t i = threadIdx.x; i < tok_bytes; i += blockDim.x) {
            dst[i] = sk[i];
            dst[kv_plane_bytes + i] = sv[i];
        }
    }
}

__global__ void __launch_bounds__(128, 4) p12_qsa_span_update_kernel(
    const uint8_t* __restrict__ stage_kv,
    const uint8_t* __restrict__ gpu_kv,
    uint8_t* __restrict__ hot_kv,
    const int32_t* __restrict__ cpu_dst_slots,
    const int32_t* __restrict__ gpu_src_pspans,
    const int32_t* __restrict__ gpu_dst_slots,
    int n_cpu_miss,
    int n_gpu_miss,
    int spans_per_block,
    size_t blk_bytes,
    size_t kv_plane_bytes,
    size_t span_bytes
) {
    int idx = blockIdx.x;
    size_t n16 = span_bytes >> 4;
    if (idx < n_cpu_miss) {
        int slot = cpu_dst_slots[idx];
        int blk = slot / spans_per_block;
        int off = slot % spans_per_block;
        uint8_t* dst_base = hot_kv + (size_t)blk * blk_bytes + (size_t)off * span_bytes;
        const uint8_t* src_base = stage_kv + (size_t)idx * (span_bytes << 1);
        const int4* sk4 = reinterpret_cast<const int4*>(src_base);
        const int4* sv4 = reinterpret_cast<const int4*>(src_base + span_bytes);
        int4* dk4 = reinterpret_cast<int4*>(dst_base);
        int4* dv4 = reinterpret_cast<int4*>(dst_base + kv_plane_bytes);
        for (size_t i = threadIdx.x; i < n16; i += blockDim.x) {
            dk4[i] = sk4[i];
            dv4[i] = sv4[i];
        }
        return;
    }
    int g = idx - n_cpu_miss;
    if (g >= n_gpu_miss) return;
    int src_p = gpu_src_pspans[g];
    int src_blk = src_p / spans_per_block;
    int src_off = src_p % spans_per_block;
    int dst_s = gpu_dst_slots[g];
    int dst_blk = dst_s / spans_per_block;
    int dst_off = dst_s % spans_per_block;
    const uint8_t* src_base = gpu_kv + (size_t)src_blk * blk_bytes + (size_t)src_off * span_bytes;
    uint8_t* dst_base = hot_kv + (size_t)dst_blk * blk_bytes + (size_t)dst_off * span_bytes;
    const int4* sk4 = reinterpret_cast<const int4*>(src_base);
    const int4* sv4 = reinterpret_cast<const int4*>(src_base + kv_plane_bytes);
    int4* dk4 = reinterpret_cast<int4*>(dst_base);
    int4* dv4 = reinterpret_cast<int4*>(dst_base + kv_plane_bytes);
    for (size_t i = threadIdx.x; i < n16; i += blockDim.x) {
        dk4[i] = sk4[i];
        dv4[i] = sv4[i];
    }
}


// ---------------------------------------------------------------------------
// QSA CPU Overflow p12 Compression + 2-Rank Shared-Memory Synchronization
// ---------------------------------------------------------------------------
// Inline fixed-size p12 token record (16-byte aligned, no external escape ring):
//   packed_tok_bytes(D) = ((D + D/2 + 4) + 15) & ~15  (e.g. D=256 -> 400 B vs 512 B FP16, -21.9%)
//     [0 .. D-1]         : sm[D]   (sign bit 7 + 7-bit BF16 mantissa; 0 if code == 15)
//     [D .. 3*D/2 - 1]   : ex[D/2] (packed 4-bit exponent codes: 0..14 => base + code, 15 => 0.0)
//     [3*D/2 .. 3*D/2+3] : uint32_t base_exp = max(0, max_exp - 14)
//     [3*D/2+4 .. end]   : zero padding to 16-byte boundary
//
// Because base_exp = max_exp - 14, all significant elements in [max / 16384, max] are encoded
// with full 7-bit BF16 mantissa and zero overflow escapes; sub-14-bit tail (< 6.1e-5 * max)
// flushes cleanly to 0.0. Unpacking runs directly on GPU into unified FP16/BF16 hot_kv.
// ---------------------------------------------------------------------------

static inline uint16_t fp16_to_bf16_rn_cpu(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f32;
    if (exp == 0u) {
        if (mant == 0u) {
            f32 = sign;
        } else {
            exp = 1u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            f32 = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f32 = sign | 0x7F800000u | (mant << 13);
    } else {
        f32 = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    if ((f32 & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((f32 >> 16) | 0x0040u);
    uint32_t r = f32 + 0x7FFFu + ((f32 >> 16) & 1u);
    return (uint16_t)(r >> 16);
}

static inline uint16_t bf16_to_fp16_rn_cpu(uint16_t b) {
    uint32_t f32 = (uint32_t)b << 16;
    uint32_t sign = (f32 >> 16) & 0x8000u;
    uint32_t raw_exp = (f32 >> 23) & 0xFFu;
    uint32_t mant = (f32 >> 13) & 0x3FFu;
    if (raw_exp == 0xFFu) {
        return (uint16_t)(sign | ((b & 0x7Fu) ? 0x7E00u : 0x7C00u));
    }
    int32_t exp = (int32_t)raw_exp - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        uint32_t m = (mant | 0x400u) >> (1 - exp);
        return (uint16_t)(sign | m);
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static inline void p12_ovf_pack_vec_cpu(
    const uint16_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int elem_dim,
    int is_bf16
) {
    uint16_t bf_buf[1024];
    uint16_t* bf = (elem_dim <= 1024) ? bf_buf : new uint16_t[elem_dim];
    uint32_t max_exp = 0u;
    if (is_bf16) {
        for (int i = 0; i < elem_dim; ++i) {
            uint16_t u = src[i];
            bf[i] = u;
            uint32_t e = (u >> 7) & 0xFFu;
            if ((u & 0x7FFFu) != 0u && e < 0xFFu && e > max_exp) max_exp = e;
        }
    } else {
        for (int i = 0; i < elem_dim; ++i) {
            uint16_t u = fp16_to_bf16_rn_cpu(src[i]);
            bf[i] = u;
            uint32_t e = (u >> 7) & 0xFFu;
            if ((u & 0x7FFFu) != 0u && e < 0xFFu && e > max_exp) max_exp = e;
        }
    }
    uint32_t base = (max_exp > 14u) ? (max_exp - 14u) : 0u;
    uint8_t* sm = dst;
    uint8_t* ex = dst + elem_dim;
    for (int i = 0; i < elem_dim; i += 2) {
        uint16_t u0 = bf[i];
        uint32_t e0 = (u0 >> 7) & 0xFFu;
        uint32_t c0;
        if ((u0 & 0x7FFFu) == 0u || e0 < base || e0 >= 0xFFu) {
            c0 = 15u;
            sm[i] = 0u;
        } else {
            c0 = e0 - base;
            if (c0 > 14u) c0 = 14u;
            sm[i] = (uint8_t)(((u0 >> 8) & 0x80u) | (u0 & 0x7Fu));
        }
        uint16_t u1 = bf[i + 1];
        uint32_t e1 = (u1 >> 7) & 0xFFu;
        uint32_t c1;
        if ((u1 & 0x7FFFu) == 0u || e1 < base || e1 >= 0xFFu) {
            c1 = 15u;
            sm[i + 1] = 0u;
        } else {
            c1 = e1 - base;
            if (c1 > 14u) c1 = 14u;
            sm[i + 1] = (uint8_t)(((u1 >> 8) & 0x80u) | (u1 & 0x7Fu));
        }
        ex[i >> 1] = (uint8_t)(c0 | (c1 << 4));
    }
    *reinterpret_cast<uint32_t*>(dst + elem_dim + (elem_dim >> 1)) = base;
    if (bf != bf_buf) delete[] bf;
}

static inline void p12_ovf_unpack_vec_cpu(
    const uint8_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int elem_dim,
    int is_bf16
) {
    const uint8_t* sm = src;
    const uint8_t* ex = src + elem_dim;
    uint32_t base = *reinterpret_cast<const uint32_t*>(src + elem_dim + (elem_dim >> 1));
    for (int i = 0; i < elem_dim; ++i) {
        uint8_t eb = ex[i >> 1];
        uint32_t code = (i & 1) ? ((uint32_t)eb >> 4) : ((uint32_t)eb & 0xFu);
        uint16_t bf_u16;
        if (code == 15u) {
            bf_u16 = 0u;
        } else {
            uint8_t b = sm[i];
            bf_u16 = (uint16_t)(((uint32_t)(b & 0x80u) << 8) | ((base + code) << 7) | (uint32_t)(b & 0x7Fu));
        }
        dst[i] = is_bf16 ? bf_u16 : bf16_to_fp16_rn_cpu(bf_u16);
    }
}

static inline void p12_shm_publish_impl(uint64_t* hdr, uint64_t seq) {
    __atomic_store_n(hdr, seq, __ATOMIC_RELEASE);
}

static inline void p12_shm_wait_impl(const uint64_t* hdr, uint64_t seq) {
    unsigned spins = 0;
    while (__atomic_load_n(hdr, __ATOMIC_ACQUIRE) < seq) {
        if (++spins < 4096u) {
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        } else {
#ifdef __linux__
            sched_yield();
#endif
        }
    }
}

template <bool IO_BF16>
__global__ void __launch_bounds__(256, 4) p12_qsa_span_update_p12_kernel(
    const uint8_t* __restrict__ stage_p12,
    const uint8_t* __restrict__ gpu_kv,
    uint8_t* __restrict__ hot_kv,
    const int32_t* __restrict__ cpu_dst_slots,
    const int32_t* __restrict__ gpu_src_pspans,
    const int32_t* __restrict__ gpu_dst_slots,
    int n_cpu_miss,
    int n_gpu_miss,
    int spans_per_block,
    int span_size,
    int elem_dim,
    size_t cpu_span_bytes,
    size_t cpu_tok_bytes,
    size_t blk_bytes,
    size_t kv_plane_bytes,
    size_t span_bytes
) {
    int idx = blockIdx.x;
    if (idx < n_cpu_miss) {
        int slot = cpu_dst_slots[idx];
        int blk = slot / spans_per_block;
        int off = slot % spans_per_block;
        uint8_t* dst_base = hot_kv + (size_t)blk * blk_bytes + (size_t)off * span_bytes;
        uint16_t* dst_k = reinterpret_cast<uint16_t*>(dst_base);
        uint16_t* dst_v = reinterpret_cast<uint16_t*>(dst_base + kv_plane_bytes);
        const uint8_t* src_base = stage_p12 + (size_t)idx * (cpu_span_bytes << 1);
        const uint8_t* src_k_span = src_base;
        const uint8_t* src_v_span = src_base + cpu_span_bytes;
        int ex_off = elem_dim;
        int base_off = elem_dim + (elem_dim >> 1);
        for (int t = 0; t < span_size; ++t) {
            const uint8_t* vk = src_k_span + (size_t)t * cpu_tok_bytes;
            const uint8_t* vv = src_v_span + (size_t)t * cpu_tok_bytes;
            uint32_t bk = *reinterpret_cast<const uint32_t*>(vk + base_off);
            uint32_t bv = *reinterpret_cast<const uint32_t*>(vv + base_off);
            uint16_t* dk = dst_k + (size_t)t * (size_t)elem_dim;
            uint16_t* dv = dst_v + (size_t)t * (size_t)elem_dim;
            for (int e = threadIdx.x; e < elem_dim; e += blockDim.x) {
                uint8_t ebk = vk[ex_off + (e >> 1)];
                uint32_t ck = (e & 1) ? ((uint32_t)ebk >> 4) : ((uint32_t)ebk & 0xFu);
                dk[e] = decode_p12_smem<IO_BF16>(vk[e], ck, bk);
                uint8_t ebv = vv[ex_off + (e >> 1)];
                uint32_t cv = (e & 1) ? ((uint32_t)ebv >> 4) : ((uint32_t)ebv & 0xFu);
                dv[e] = decode_p12_smem<IO_BF16>(vv[e], cv, bv);
            }
        }
        return;
    }
    int g = idx - n_cpu_miss;
    if (g >= n_gpu_miss) return;
    size_t n16 = span_bytes >> 4;
    int src_p = gpu_src_pspans[g];
    int src_blk = src_p / spans_per_block;
    int src_off = src_p % spans_per_block;
    int dst_s = gpu_dst_slots[g];
    int dst_blk = dst_s / spans_per_block;
    int dst_off = dst_s % spans_per_block;
    const uint8_t* src_base = gpu_kv + (size_t)src_blk * blk_bytes + (size_t)src_off * span_bytes;
    uint8_t* dst_base = hot_kv + (size_t)dst_blk * blk_bytes + (size_t)dst_off * span_bytes;
    const int4* sk4 = reinterpret_cast<const int4*>(src_base);
    const int4* sv4 = reinterpret_cast<const int4*>(src_base + kv_plane_bytes);
    int4* dk4 = reinterpret_cast<int4*>(dst_base);
    int4* dv4 = reinterpret_cast<int4*>(dst_base + kv_plane_bytes);
    for (size_t i = threadIdx.x; i < n16; i += blockDim.x) {
        dk4[i] = sk4[i];
        dv4[i] = sv4[i];
    }
}


template <bool IO_BF16>
__global__ void __launch_bounds__(256, 4) p12_ovf_pack_tokens_kernel(
    const uint16_t* __restrict__ src_k,
    const uint16_t* __restrict__ src_v,
    uint8_t* __restrict__ dst_p12,
    int n_tok,
    int elem_dim,
    int p12_tok_bytes
) {
    int kv = blockIdx.x & 1;
    int tok = blockIdx.x >> 1;
    if (tok >= n_tok) return;
    const uint16_t* src = (kv == 0 ? src_k : src_v) + (size_t)tok * (size_t)elem_dim;
    uint8_t* dst = dst_p12 + (size_t)blockIdx.x * (size_t)p12_tok_bytes;

    // Pass 1: find max BF16 exponent across elem_dim using warp + SMEM reduction
    __shared__ uint32_t warp_max[8];
    uint32_t local_max = 0u;
    for (int e = threadIdx.x; e < elem_dim; e += blockDim.x) {
        uint16_t u = src[e];
        uint16_t bf = IO_BF16 ? u : f32_to_bf16_rn(__half2float(__ushort_as_half(u)));
        uint32_t ex = (bf >> 7) & 0xFFu;
        if ((bf & 0x7FFFu) != 0u && ex < 0xFFu && ex > local_max) local_max = ex;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint32_t other = __shfl_xor_sync(0xffffffffu, local_max, offset);
        if (other > local_max) local_max = other;
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) warp_max[wid] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t m = warp_max[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (warp_max[w] > m) m = warp_max[w];
        }
        warp_max[0] = (m > 14u) ? (m - 14u) : 0u;
        *reinterpret_cast<uint32_t*>(dst + elem_dim + (elem_dim >> 1)) = warp_max[0];
    }
    __syncthreads();
    uint32_t base = warp_max[0];

    // Pass 2: each thread encodes 2 adjacent elements (pair i = 2*e_pair, 2*e_pair+1) so ex writes are conflict-free
    uint8_t* sm = dst;
    uint8_t* ex = dst + elem_dim;
    int half_dim = elem_dim >> 1;
    for (int j = threadIdx.x; j < half_dim; j += blockDim.x) {
        int i0 = j << 1;
        uint16_t u0 = src[i0];
        uint16_t bf0 = IO_BF16 ? u0 : f32_to_bf16_rn(__half2float(__ushort_as_half(u0)));
        uint32_t e0 = (bf0 >> 7) & 0xFFu;
        uint32_t c0;
        if ((bf0 & 0x7FFFu) == 0u || e0 < base || e0 >= 0xFFu) {
            c0 = 15u;
            sm[i0] = 0u;
        } else {
            c0 = e0 - base;
            if (c0 > 14u) c0 = 14u;
            sm[i0] = (uint8_t)(((bf0 >> 8) & 0x80u) | (bf0 & 0x7Fu));
        }

        uint16_t u1 = src[i0 + 1];
        uint16_t bf1 = IO_BF16 ? u1 : f32_to_bf16_rn(__half2float(__ushort_as_half(u1)));
        uint32_t e1 = (bf1 >> 7) & 0xFFu;
        uint32_t c1;
        if ((bf1 & 0x7FFFu) == 0u || e1 < base || e1 >= 0xFFu) {
            c1 = 15u;
            sm[i0 + 1] = 0u;
        } else {
            c1 = e1 - base;
            if (c1 > 14u) c1 = 14u;
            sm[i0 + 1] = (uint8_t)(((bf1 >> 8) & 0x80u) | (bf1 & 0x7Fu));
        }
        ex[j] = (uint8_t)(c0 | (c1 << 4));
    }
}

template <bool IO_BF16>
__global__ void __launch_bounds__(256, 4) p12_ovf_unpack_blocks_kernel(
    const uint8_t* __restrict__ src_p12,
    uint16_t* __restrict__ dst_kv,
    int n_blks,
    int page_size,
    int elem_dim,
    int p12_tok_bytes
) {
    int kv = blockIdx.x & 1;
    int bi = blockIdx.x >> 1;
    if (bi >= n_blks) return;
    size_t src_plane = (size_t)page_size * (size_t)p12_tok_bytes;
    size_t dst_plane = (size_t)page_size * (size_t)elem_dim;
    const uint8_t* sp = src_p12 + (size_t)bi * (src_plane << 1) + (size_t)kv * src_plane;
    uint16_t* dp = dst_kv + (size_t)bi * (dst_plane << 1) + (size_t)kv * dst_plane;
    int ex_off = elem_dim;
    int base_off = elem_dim + (elem_dim >> 1);
    for (int t = 0; t < page_size; ++t) {
        const uint8_t* vec = sp + (size_t)t * (size_t)p12_tok_bytes;
        uint32_t base = *reinterpret_cast<const uint32_t*>(vec + base_off);
        uint16_t* dst = dp + (size_t)t * (size_t)elem_dim;
        for (int e = threadIdx.x; e < elem_dim; e += blockDim.x) {
            uint8_t eb = vec[ex_off + (e >> 1)];
            uint32_t c = (e & 1) ? ((uint32_t)eb >> 4) : ((uint32_t)eb & 0xFu);
            dst[e] = decode_p12_smem<IO_BF16>(vec[e], c, base);
        }
    }
}

extern "C" {

void p12_qsa_span_invalidate(
    const int32_t* pspans,
    int n_inv,
    int max_pspans,
    int n_slots,
    int32_t* pspan_to_slot,
    int32_t* slot_to_pspan
) {
    for (int i = 0; i < n_inv; ++i) {
        int32_t p = pspans[i];
        if (p < 0 || p >= max_pspans) continue;
        int32_t s = pspan_to_slot[p];
        if (s >= 0 && s < n_slots) {
            slot_to_pspan[s] = -1;
        }
        pspan_to_slot[p] = -1;
    }
}

static int p12_qsa_span_cache_step_impl(
    const int32_t* pspan_in,
    const int32_t* idx_in,
    int n_elems,
    int span_size,
    int spans_per_block,
    int n_gpu_spans,
    int max_pspans,
    int n_slots,
    int32_t* pspan_to_slot,
    int32_t* slot_to_pspan,
    uint32_t* slot_stamp,
    uint32_t step_id,
    int32_t* clock_hand_io,
    const uint8_t* cpu_kv,
    size_t blk_bytes,
    size_t kv_plane_bytes,
    size_t span_bytes,
    uint8_t* pin_k_out,
    uint8_t* pin_v_out,
    int32_t* compact_idx_out,
    int32_t* cpu_miss_dst_slots,
    int32_t* gpu_miss_src_pspans,
    int32_t* gpu_miss_dst_slots,
    int32_t* scratch_miss_pspans,
    int32_t* scratch_cpu_miss_pspans,
    int32_t* out_counts,
    bool direct_gpu
) {
    int n_miss = 0;
    int n_protected = 0;

    // Pass 1: mark hits as protected for this step, collect unique misses.
    // In direct_gpu mode, spans already resident in gpu_kv (p < n_gpu_spans) bypass
    // hot_kv completely (zero eviction, zero GPU->GPU copy, gmiss == 0).
    for (int i = 0; i < n_elems; ++i) {
        int32_t p = pspan_in[i];
        if (p < 0 || p >= max_pspans) continue;
        if (direct_gpu && p < n_gpu_spans) continue;
        int32_t s = pspan_to_slot[p];
        if (s >= 0) {
            if (slot_stamp[s] != step_id) {
                slot_stamp[s] = step_id;
                n_protected++;
            }
        } else if (s == -1) {
            if (n_miss >= n_slots) {
                for (int j = 0; j < n_miss; ++j) pspan_to_slot[scratch_miss_pspans[j]] = -1;
                return -1;
            }
            pspan_to_slot[p] = -2;
            scratch_miss_pspans[n_miss++] = p;
        }
    }

    if (n_protected + n_miss > n_slots) {
        for (int j = 0; j < n_miss; ++j) pspan_to_slot[scratch_miss_pspans[j]] = -1;
        return -1;
    }

    // Pass 2: assign slots via Second-Chance Clock.
    int32_t hand = *clock_hand_io;
    if (hand < 0 || hand >= n_slots) hand = 0;
    int n_cpu_miss = 0;
    int n_gpu_miss = 0;

    for (int j = 0; j < n_miss; ++j) {
        for (;;) {
            uint32_t st = slot_stamp[hand];
            if (st == step_id) {
                hand++;
                if (hand >= n_slots) hand = 0;
                continue;
            }
            if (st != 0 && st + 1 >= step_id) {
                slot_stamp[hand] = 0;
                hand++;
                if (hand >= n_slots) hand = 0;
                continue;
            }
            break;
        }
        int32_t old_p = slot_to_pspan[hand];
        if (old_p >= 0 && old_p < max_pspans) {
            pspan_to_slot[old_p] = -1;
        }
        int32_t p = scratch_miss_pspans[j];
        slot_to_pspan[hand] = p;
        pspan_to_slot[p] = hand;
        slot_stamp[hand] = step_id;
        if (p >= n_gpu_spans) {
            scratch_cpu_miss_pspans[n_cpu_miss] = p;
            cpu_miss_dst_slots[n_cpu_miss] = hand;
            n_cpu_miss++;
        } else {
            gpu_miss_src_pspans[n_gpu_miss] = p;
            gpu_miss_dst_slots[n_gpu_miss] = hand;
            n_gpu_miss++;
        }
        hand++;
        if (hand >= n_slots) hand = 0;
    }
    *clock_hand_io = hand;

    // Pass 3: remap logical indices -> unified_kv (direct_gpu) or compact hot_kv indices.
    if (direct_gpu) {
        for (int i = 0; i < n_elems; ++i) {
            int32_t p = pspan_in[i];
            if (p < 0 || p >= max_pspans) {
                compact_idx_out[i] = -1;
            } else if (p < n_gpu_spans) {
                compact_idx_out[i] = p * span_size + (idx_in[i] % span_size);
            } else {
                compact_idx_out[i] = (n_gpu_spans + pspan_to_slot[p]) * span_size + (idx_in[i] % span_size);
            }
        }
    } else {
        for (int i = 0; i < n_elems; ++i) {
            int32_t p = pspan_in[i];
            if (p < 0 || p >= max_pspans) {
                compact_idx_out[i] = -1;
            } else {
                compact_idx_out[i] = pspan_to_slot[p] * span_size + (idx_in[i] % span_size);
            }
        }
    }

    // Pass 4: single-threaded CPU gather into contiguous pinned staging buffers.
    if (n_cpu_miss > 0) {
        for (int m = 0; m < n_cpu_miss; ++m) {
            int32_t rel = scratch_cpu_miss_pspans[m] - n_gpu_spans;
            int32_t b_cpu = rel / spans_per_block;
            int32_t off_s = rel % spans_per_block;
            const uint8_t* blk_base = cpu_kv + (size_t)b_cpu * blk_bytes;
            const uint8_t* src_k = blk_base + (size_t)off_s * span_bytes;
            const uint8_t* src_v = blk_base + kv_plane_bytes + (size_t)off_s * span_bytes;
            memcpy(pin_k_out + (size_t)m * span_bytes, src_k, span_bytes);
            memcpy(pin_v_out + (size_t)m * span_bytes, src_v, span_bytes);
        }
    }

    out_counts[0] = n_cpu_miss;
    out_counts[1] = n_gpu_miss;
    return 0;
}

int p12_qsa_span_cache_step(
    const int32_t* pspan_in, const int32_t* idx_in, int n_elems,
    int span_size, int spans_per_block, int n_gpu_spans, int max_pspans, int n_slots,
    int32_t* pspan_to_slot, int32_t* slot_to_pspan, uint32_t* slot_stamp,
    uint32_t step_id, int32_t* clock_hand_io, const uint8_t* cpu_kv,
    size_t blk_bytes, size_t kv_plane_bytes, size_t span_bytes,
    uint8_t* pin_k_out, uint8_t* pin_v_out, int32_t* compact_idx_out,
    int32_t* cpu_miss_dst_slots, int32_t* gpu_miss_src_pspans, int32_t* gpu_miss_dst_slots,
    int32_t* scratch_miss_pspans, int32_t* scratch_cpu_miss_pspans, int32_t* out_counts
) {
    return p12_qsa_span_cache_step_impl(
        pspan_in, idx_in, n_elems, span_size, spans_per_block, n_gpu_spans, max_pspans, n_slots,
        pspan_to_slot, slot_to_pspan, slot_stamp, step_id, clock_hand_io, cpu_kv,
        blk_bytes, kv_plane_bytes, span_bytes, pin_k_out, pin_v_out, compact_idx_out,
        cpu_miss_dst_slots, gpu_miss_src_pspans, gpu_miss_dst_slots,
        scratch_miss_pspans, scratch_cpu_miss_pspans, out_counts, false);
}

int p12_qsa_span_cache_step_direct(
    const int32_t* pspan_in, const int32_t* idx_in, int n_elems,
    int span_size, int spans_per_block, int n_gpu_spans, int max_pspans, int n_slots,
    int32_t* pspan_to_slot, int32_t* slot_to_pspan, uint32_t* slot_stamp,
    uint32_t step_id, int32_t* clock_hand_io, const uint8_t* cpu_kv,
    size_t blk_bytes, size_t kv_plane_bytes, size_t span_bytes,
    uint8_t* pin_k_out, uint8_t* pin_v_out, int32_t* compact_idx_out,
    int32_t* cpu_miss_dst_slots, int32_t* gpu_miss_src_pspans, int32_t* gpu_miss_dst_slots,
    int32_t* scratch_miss_pspans, int32_t* scratch_cpu_miss_pspans, int32_t* out_counts
) {
    return p12_qsa_span_cache_step_impl(
        pspan_in, idx_in, n_elems, span_size, spans_per_block, n_gpu_spans, max_pspans, n_slots,
        pspan_to_slot, slot_to_pspan, slot_stamp, step_id, clock_hand_io, cpu_kv,
        blk_bytes, kv_plane_bytes, span_bytes, pin_k_out, pin_v_out, compact_idx_out,
        cpu_miss_dst_slots, gpu_miss_src_pspans, gpu_miss_dst_slots,
        scratch_miss_pspans, scratch_cpu_miss_pspans, out_counts, true);
}

int p12_qsa_span_scatter_cuda(
    const void* stage_k,
    const void* stage_v,
    void* hot_kv,
    const int32_t* dst_slots,
    int n_miss,
    int spans_per_block,
    size_t blk_bytes,
    size_t kv_plane_bytes,
    size_t span_bytes,
    void* stream_ptr
) {
    if (n_miss <= 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    p12_qsa_span_scatter_kernel<<<n_miss, 128, 0, st>>>(
        reinterpret_cast<const uint8_t*>(stage_k),
        reinterpret_cast<const uint8_t*>(stage_v),
        reinterpret_cast<uint8_t*>(hot_kv),
        dst_slots,
        n_miss,
        spans_per_block,
        blk_bytes,
        kv_plane_bytes,
        span_bytes
    );
    return p12_kv_check_launch("p12_qsa_span_scatter_cuda");
}

int p12_qsa_span_copy_gpu_cuda(
    const void* gpu_kv,
    void* hot_kv,
    const int32_t* src_pspans,
    const int32_t* dst_slots,
    int n_miss,
    int spans_per_block,
    size_t blk_bytes,
    size_t kv_plane_bytes,
    size_t span_bytes,
    void* stream_ptr
) {
    if (n_miss <= 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    p12_qsa_span_copy_gpu_kernel<<<n_miss, 128, 0, st>>>(
        reinterpret_cast<const uint8_t*>(gpu_kv),
        reinterpret_cast<uint8_t*>(hot_kv),
        src_pspans,
        dst_slots,
        n_miss,
        spans_per_block,
        blk_bytes,
        kv_plane_bytes,
        span_bytes
    );
    return p12_kv_check_launch("p12_qsa_span_copy_gpu_cuda");
}

static int p12_qsa_decode_step_bt_impl(
    const int64_t* wr_slots,
    const uint8_t* wr_k,
    const uint8_t* wr_v,
    int n_wr,
    const int32_t* idx_in,
    int n_q,
    int k_w,
    const int32_t* bt_cpu,
    int bt_rows,
    int bt_cols,
    int bt_stride,
    const int32_t* t2r_in,
    int page_size,
    int span_size,
    int spans_per_block,
    int n_gpu,
    int n_cpu,
    int n_gpu_spans,
    int max_pspans,
    int n_slots,
    int32_t* pspan_to_slot,
    int32_t* slot_to_pspan,
    uint32_t* slot_stamp,
    uint32_t step_id,
    int32_t* clock_hand_io,
    uint8_t* cpu_kv,
    size_t blk_bytes,
    size_t kv_plane_bytes,
    size_t span_bytes,
    size_t tok_bytes,
    uint8_t* pin_kv_out,
    int32_t* meta_out,
    int32_t* pspan_tmp,
    int32_t* scratch_miss_pspans,
    int32_t* scratch_cpu_miss_pspans,
    int32_t* scratch_gpu_src,
    int32_t* scratch_gpu_dst,
    int32_t* out_counts,
    bool direct_gpu,
    int p12_elem_dim = 0,
    int is_bf16 = 0,
    size_t cpu_tok_bytes = 0,
    uint64_t* shm_hdr = nullptr,
    int shm_role = 0,
    uint64_t* shm_seq = nullptr
) {
    size_t c_tok_b = (p12_elem_dim > 0 && cpu_tok_bytes > 0) ? cpu_tok_bytes : tok_bytes;
    // Phase 0: write overflow KV tokens directly into cpu_kv and invalidate written spans.
    if (n_wr > 0 && wr_slots != nullptr) {
        bool any_ovf_wr = false;
        for (int w = 0; w < n_wr; ++w) {
            int64_t s = wr_slots[w];
            if (s < 0) continue;
            int64_t blk = s / page_size;
            int64_t off = s % page_size;
            int64_t b_cpu = blk - n_gpu;
            if (b_cpu >= 0 && b_cpu < n_cpu) {
                any_ovf_wr = true;
                if (shm_role != 2 && wr_k != nullptr && wr_v != nullptr) {
                    uint8_t* dst = cpu_kv + (size_t)b_cpu * blk_bytes + (size_t)off * c_tok_b;
                    if (p12_elem_dim > 0) {
                        p12_ovf_pack_vec_cpu(
                            reinterpret_cast<const uint16_t*>(wr_k + (size_t)w * tok_bytes),
                            dst, p12_elem_dim, is_bf16);
                        p12_ovf_pack_vec_cpu(
                            reinterpret_cast<const uint16_t*>(wr_v + (size_t)w * tok_bytes),
                            dst + kv_plane_bytes, p12_elem_dim, is_bf16);
                    } else {
                        memcpy(dst, wr_k + (size_t)w * tok_bytes, tok_bytes);
                        memcpy(dst + kv_plane_bytes, wr_v + (size_t)w * tok_bytes, tok_bytes);
                    }
                }
            }
            int64_t p64 = s / span_size;
            if ((!direct_gpu || p64 >= n_gpu_spans) && p64 >= 0 && p64 < max_pspans) {
                int32_t p = (int32_t)p64;
                int32_t slot = pspan_to_slot[p];
                if (slot >= 0 && slot < n_slots) {
                    slot_to_pspan[slot] = -1;
                }
                pspan_to_slot[p] = -1;
            }
        }
        if (any_ovf_wr && shm_hdr != nullptr && shm_seq != nullptr) {
            uint64_t seq = ++(*shm_seq);
            if (shm_role == 1) {
                p12_shm_publish_impl(shm_hdr, seq);
            } else if (shm_role == 2) {
                p12_shm_wait_impl(shm_hdr, seq);
            }
        }
    }

    int n_elems = n_q * k_w;
    int n_miss = 0;
    int n_protected = 0;

    bool pow2_layout = ((page_size & (page_size - 1)) == 0) && ((span_size & (span_size - 1)) == 0);
    int page_shift = 0, span_shift = 0;
    int page_mask = page_size - 1;
    int span_mask = span_size - 1;
    if (pow2_layout) {
        for (int t = page_size; t > 1; t >>= 1) page_shift++;
        for (int t = span_size; t > 1; t >>= 1) span_shift++;
    }

    // Phase 1: compute physical span from bt_cpu + idx_in, protect hits, collect unique misses.
    // In direct_gpu mode, spans in gpu_kv (p < n_gpu_spans) are referenced directly in unified_kv
    // without consuming any hot_kv slot, causing zero GPU->GPU copies and zero GPU-induced evictions.
    for (int q = 0; q < n_q; ++q) {
        int req = (bt_rows == 1 || t2r_in == nullptr) ? 0 : t2r_in[q];
        if (req < 0) req = 0;
        else if (req >= bt_rows) req = bt_rows - 1;
        const int32_t* bt_row = bt_cpu + (size_t)req * bt_stride;
        int base = q * k_w;
        int c = 0;
        while (c < k_w) {
            int i = base + c;
            int32_t tok = idx_in[i];
            int run = 1;
            if (pow2_layout && span_size == 4 && c + 3 < k_w && tok >= 0 && (tok & 3) == 0 &&
                idx_in[i + 1] == tok + 1 && idx_in[i + 2] == tok + 2 && idx_in[i + 3] == tok + 3) {
                run = 4;
            }
            int32_t p = -1;
            if (tok >= 0 && bt_cols > 0) {
                int32_t lblk = pow2_layout ? (tok >> page_shift) : (tok / page_size);
                if (lblk >= bt_cols) lblk = bt_cols - 1;
                int32_t pblk = bt_row[lblk];
                if (pblk >= 0) {
                    int32_t in_blk = pow2_layout ? ((tok & page_mask) >> span_shift)
                                                 : ((tok % page_size) / span_size);
                    p = pblk * spans_per_block + in_blk;
                }
            }
            pspan_tmp[i] = p;
            if (run == 4) {
                pspan_tmp[i + 1] = p;
                pspan_tmp[i + 2] = p;
                pspan_tmp[i + 3] = p;
            }
            c += run;
            if (p < 0 || p >= max_pspans) continue;
            if (direct_gpu && p < n_gpu_spans) continue;
            int32_t s = pspan_to_slot[p];
            if (s >= 0) {
                if (slot_stamp[s] != step_id) {
                    slot_stamp[s] = step_id;
                    n_protected++;
                }
            } else if (s == -1) {
                if (n_miss >= n_slots) {
                    for (int j = 0; j < n_miss; ++j) pspan_to_slot[scratch_miss_pspans[j]] = -1;
                    return -1;
                }
                pspan_to_slot[p] = -2;
                scratch_miss_pspans[n_miss++] = p;
            }
        }
    }

    if (n_protected + n_miss > n_slots) {
        for (int j = 0; j < n_miss; ++j) pspan_to_slot[scratch_miss_pspans[j]] = -1;
        return -1;
    }

    // Phase 2: Second-Chance Clock eviction and slot assignment.
    int32_t hand = *clock_hand_io;
    if (hand < 0 || hand >= n_slots) hand = 0;
    int n_cpu_miss = 0;
    int n_gpu_miss = 0;
    int32_t* cpu_dst_out = meta_out + n_elems;

    for (int j = 0; j < n_miss; ++j) {
        for (;;) {
            uint32_t st = slot_stamp[hand];
            if (st == step_id) {
                hand++;
                if (hand >= n_slots) hand = 0;
                continue;
            }
            if (st != 0 && st + 1 >= step_id) {
                slot_stamp[hand] = 0;
                hand++;
                if (hand >= n_slots) hand = 0;
                continue;
            }
            break;
        }
        int32_t old_p = slot_to_pspan[hand];
        if (old_p >= 0 && old_p < max_pspans) {
            pspan_to_slot[old_p] = -1;
        }
        int32_t p = scratch_miss_pspans[j];
        slot_to_pspan[hand] = p;
        pspan_to_slot[p] = hand;
        slot_stamp[hand] = step_id;
        if (p >= n_gpu_spans) {
            scratch_cpu_miss_pspans[n_cpu_miss] = p;
            cpu_dst_out[n_cpu_miss] = hand;
            n_cpu_miss++;
        } else {
            scratch_gpu_src[n_gpu_miss] = p;
            scratch_gpu_dst[n_gpu_miss] = hand;
            n_gpu_miss++;
        }
        hand++;
        if (hand >= n_slots) hand = 0;
    }
    *clock_hand_io = hand;

    if (n_gpu_miss > 0) {
        memcpy(meta_out + n_elems + n_cpu_miss, scratch_gpu_src, (size_t)n_gpu_miss * sizeof(int32_t));
        memcpy(meta_out + n_elems + n_cpu_miss + n_gpu_miss, scratch_gpu_dst, (size_t)n_gpu_miss * sizeof(int32_t));
    }

    // Phase 3: remap logical indices -> unified_kv (direct_gpu) or compact hot_kv indices.
    if (direct_gpu) {
        if (pow2_layout) {
            int i = 0;
            while (i < n_elems) {
                int32_t p = pspan_tmp[i];
                if (span_size == 4 && i + 3 < n_elems &&
                    pspan_tmp[i + 1] == p && pspan_tmp[i + 2] == p && pspan_tmp[i + 3] == p &&
                    (idx_in[i] & 3) == 0 &&
                    idx_in[i + 1] == idx_in[i] + 1 && idx_in[i + 2] == idx_in[i] + 2 && idx_in[i + 3] == idx_in[i] + 3) {
                    if (p < 0 || p >= max_pspans) {
                        meta_out[i] = -1; meta_out[i + 1] = -1; meta_out[i + 2] = -1; meta_out[i + 3] = -1;
                    } else {
                        int32_t base_m = (p < n_gpu_spans ? p : (n_gpu_spans + pspan_to_slot[p])) << 2;
                        meta_out[i] = base_m;
                        meta_out[i + 1] = base_m + 1;
                        meta_out[i + 2] = base_m + 2;
                        meta_out[i + 3] = base_m + 3;
                    }
                    i += 4;
                    continue;
                }
                if (p < 0 || p >= max_pspans) {
                    meta_out[i] = -1;
                } else if (p < n_gpu_spans) {
                    meta_out[i] = (p << span_shift) + (idx_in[i] & span_mask);
                } else {
                    meta_out[i] = ((n_gpu_spans + pspan_to_slot[p]) << span_shift) + (idx_in[i] & span_mask);
                }
                ++i;
            }
        } else {
            for (int i = 0; i < n_elems; ++i) {
                int32_t p = pspan_tmp[i];
                if (p < 0 || p >= max_pspans) {
                    meta_out[i] = -1;
                } else if (p < n_gpu_spans) {
                    meta_out[i] = p * span_size + (idx_in[i] % span_size);
                } else {
                    meta_out[i] = (n_gpu_spans + pspan_to_slot[p]) * span_size + (idx_in[i] % span_size);
                }
            }
        }
    } else if (pow2_layout) {
        for (int i = 0; i < n_elems; ++i) {
            int32_t p = pspan_tmp[i];
            if (p < 0 || p >= max_pspans) {
                meta_out[i] = -1;
            } else {
                meta_out[i] = (pspan_to_slot[p] << span_shift) + (idx_in[i] & span_mask);
            }
        }
    } else {
        for (int i = 0; i < n_elems; ++i) {
            int32_t p = pspan_tmp[i];
            if (p < 0 || p >= max_pspans) {
                meta_out[i] = -1;
            } else {
                meta_out[i] = pspan_to_slot[p] * span_size + (idx_in[i] % span_size);
            }
        }
    }

    // Phase 4: gather CPU miss spans into contiguous interleaved pinned buffer [n_cpu_miss, 2, span_bytes].
    if (n_cpu_miss > 0) {
        size_t pair_bytes = span_bytes << 1;
        for (int m = 0; m < n_cpu_miss; ++m) {
            if (m + 6 < n_cpu_miss) {
                int32_t nrel6 = scratch_cpu_miss_pspans[m + 6] - n_gpu_spans;
                int32_t nb6 = nrel6 / spans_per_block;
                int32_t no6 = nrel6 % spans_per_block;
                const uint8_t* nb6_k = cpu_kv + (size_t)nb6 * blk_bytes + (size_t)no6 * span_bytes;
                __builtin_prefetch(nb6_k, 0, 0);
                __builtin_prefetch(nb6_k + kv_plane_bytes, 0, 0);
            }
            if (m + 2 < n_cpu_miss) {
                int32_t nrel = scratch_cpu_miss_pspans[m + 2] - n_gpu_spans;
                int32_t nb = nrel / spans_per_block;
                int32_t no = nrel % spans_per_block;
                const uint8_t* nbase = cpu_kv + (size_t)nb * blk_bytes + (size_t)no * span_bytes;
                const uint8_t* nbase_v = nbase + kv_plane_bytes;
                for (size_t pf = 0; pf < span_bytes; pf += 256) {
                    __builtin_prefetch(nbase + pf, 0, 1);
                    __builtin_prefetch(nbase_v + pf, 0, 1);
                }
            }
            int32_t rel = scratch_cpu_miss_pspans[m] - n_gpu_spans;
            int32_t b_cpu = rel / spans_per_block;
            int32_t off_s = rel % spans_per_block;
            const uint8_t* blk_base = cpu_kv + (size_t)b_cpu * blk_bytes;
            const uint8_t* src_k = blk_base + (size_t)off_s * span_bytes;
            const uint8_t* src_v = blk_base + kv_plane_bytes + (size_t)off_s * span_bytes;
            uint8_t* dst_pair = pin_kv_out + (size_t)m * pair_bytes;
            memcpy(dst_pair, src_k, span_bytes);
            memcpy(dst_pair + span_bytes, src_v, span_bytes);
        }
    }

    out_counts[0] = n_cpu_miss;
    out_counts[1] = n_gpu_miss;
    return 0;
}

int p12_qsa_decode_step_bt(
    const int64_t* wr_slots, const uint8_t* wr_k, const uint8_t* wr_v, int n_wr,
    const int32_t* idx_in, int n_q, int k_w,
    const int32_t* bt_cpu, int bt_rows, int bt_cols, int bt_stride, const int32_t* t2r_in,
    int page_size, int span_size, int spans_per_block,
    int n_gpu, int n_cpu, int n_gpu_spans, int max_pspans, int n_slots,
    int32_t* pspan_to_slot, int32_t* slot_to_pspan, uint32_t* slot_stamp,
    uint32_t step_id, int32_t* clock_hand_io, uint8_t* cpu_kv,
    size_t blk_bytes, size_t kv_plane_bytes, size_t span_bytes, size_t tok_bytes,
    uint8_t* pin_kv_out, int32_t* meta_out, int32_t* pspan_tmp,
    int32_t* scratch_miss_pspans, int32_t* scratch_cpu_miss_pspans,
    int32_t* scratch_gpu_src, int32_t* scratch_gpu_dst, int32_t* out_counts
) {
    return p12_qsa_decode_step_bt_impl(
        wr_slots, wr_k, wr_v, n_wr, idx_in, n_q, k_w, bt_cpu, bt_rows, bt_cols, bt_stride, t2r_in,
        page_size, span_size, spans_per_block, n_gpu, n_cpu, n_gpu_spans, max_pspans, n_slots,
        pspan_to_slot, slot_to_pspan, slot_stamp, step_id, clock_hand_io, cpu_kv,
        blk_bytes, kv_plane_bytes, span_bytes, tok_bytes, pin_kv_out, meta_out, pspan_tmp,
        scratch_miss_pspans, scratch_cpu_miss_pspans, scratch_gpu_src, scratch_gpu_dst, out_counts, false);
}

int p12_qsa_decode_step_bt_direct(
    const int64_t* wr_slots, const uint8_t* wr_k, const uint8_t* wr_v, int n_wr,
    const int32_t* idx_in, int n_q, int k_w,
    const int32_t* bt_cpu, int bt_rows, int bt_cols, int bt_stride, const int32_t* t2r_in,
    int page_size, int span_size, int spans_per_block,
    int n_gpu, int n_cpu, int n_gpu_spans, int max_pspans, int n_slots,
    int32_t* pspan_to_slot, int32_t* slot_to_pspan, uint32_t* slot_stamp,
    uint32_t step_id, int32_t* clock_hand_io, uint8_t* cpu_kv,
    size_t blk_bytes, size_t kv_plane_bytes, size_t span_bytes, size_t tok_bytes,
    uint8_t* pin_kv_out, int32_t* meta_out, int32_t* pspan_tmp,
    int32_t* scratch_miss_pspans, int32_t* scratch_cpu_miss_pspans,
    int32_t* scratch_gpu_src, int32_t* scratch_gpu_dst, int32_t* out_counts
) {
    return p12_qsa_decode_step_bt_impl(
        wr_slots, wr_k, wr_v, n_wr, idx_in, n_q, k_w, bt_cpu, bt_rows, bt_cols, bt_stride, t2r_in,
        page_size, span_size, spans_per_block, n_gpu, n_cpu, n_gpu_spans, max_pspans, n_slots,
        pspan_to_slot, slot_to_pspan, slot_stamp, step_id, clock_hand_io, cpu_kv,
        blk_bytes, kv_plane_bytes, span_bytes, tok_bytes, pin_kv_out, meta_out, pspan_tmp,
        scratch_miss_pspans, scratch_cpu_miss_pspans, scratch_gpu_src, scratch_gpu_dst, out_counts, true);
}

void p12_qsa_advise_hugepage(void* ptr, size_t bytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (!ptr || bytes < (2u << 20)) return;
    uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
    uintptr_t end = a + bytes;
    uintptr_t start = (a + 4095u) & ~uintptr_t(4095u);
    if (end > start) {
        (void)madvise(reinterpret_cast<void*>(start), (size_t)(end - start), MADV_HUGEPAGE);
    }
#else
    (void)ptr;
    (void)bytes;
#endif
}

int p12_qsa_write_gpu_slots_cuda(
    const void* src_k,
    const void* src_v,
    void* gpu_kv,
    const int64_t* slots,
    int n_tok,
    int64_t gpu_slot_limit,
    int page_size,
    size_t blk_bytes,
    size_t kv_plane_bytes,
    size_t tok_bytes,
    void* stream_ptr
) {
    if (n_tok <= 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    p12_qsa_write_gpu_slots_kernel<<<n_tok, 128, 0, st>>>(
        reinterpret_cast<const uint8_t*>(src_k),
        reinterpret_cast<const uint8_t*>(src_v),
        reinterpret_cast<uint8_t*>(gpu_kv),
        slots,
        n_tok,
        gpu_slot_limit,
        page_size,
        blk_bytes,
        kv_plane_bytes,
        tok_bytes
    );
    return p12_kv_check_launch("p12_qsa_write_gpu_slots_cuda");
}

int p12_qsa_span_update_cuda(
    const void* stage_kv,
    const void* gpu_kv,
    void* hot_kv,
    const int32_t* cpu_dst_slots,
    const int32_t* gpu_src_pspans,
    const int32_t* gpu_dst_slots,
    int n_cpu_miss,
    int n_gpu_miss,
    int spans_per_block,
    size_t blk_bytes,
    size_t kv_plane_bytes,
    size_t span_bytes,
    void* stream_ptr
) {
    int total = n_cpu_miss + n_gpu_miss;
    if (total <= 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    p12_qsa_span_update_kernel<<<total, 128, 0, st>>>(
        reinterpret_cast<const uint8_t*>(stage_kv),
        reinterpret_cast<const uint8_t*>(gpu_kv),
        reinterpret_cast<uint8_t*>(hot_kv),
        cpu_dst_slots,
        gpu_src_pspans,
        gpu_dst_slots,
        n_cpu_miss,
        n_gpu_miss,
        spans_per_block,
        blk_bytes,
        kv_plane_bytes,
        span_bytes
    );
    return p12_kv_check_launch("p12_qsa_span_update_cuda");
}

static int p12_qsa_bridge_cuda_impl(
    const void* wr_slots_gpu,
    const void* wr_k_gpu,
    const void* wr_v_gpu,
    int n_wr,
    const void* idx_gpu,
    int n_q,
    int k_w,
    const void* t2r_gpu,
    const int32_t* bt_cpu,
    int bt_rows,
    int bt_cols,
    int bt_stride,
    int page_size,
    int span_size,
    int spans_per_block,
    int n_gpu,
    int n_cpu,
    int n_gpu_spans,
    int max_pspans,
    int n_slots,
    int32_t* pspan_to_slot,
    int32_t* slot_to_pspan,
    uint32_t* slot_stamp,
    uint32_t step_id,
    int32_t* clock_hand_io,
    const void* gpu_kv,
    uint8_t* cpu_kv,
    void* hot_kv,
    size_t blk_bytes,
    size_t kv_plane_bytes,
    size_t span_bytes,
    size_t tok_bytes,
    void* pin_wr_slots,
    void* pin_wr_k,
    void* pin_wr_v,
    void* pin_idx,
    void* pin_t2r,
    void* pin_kv_out,
    void* pin_meta_out,
    void* gpu_stage_kv,
    void* gpu_meta,
    int32_t* pspan_tmp,
    int32_t* scratch_miss_pspans,
    int32_t* scratch_cpu_miss_pspans,
    int32_t* scratch_gpu_src,
    int32_t* scratch_gpu_dst,
    int32_t* out_counts,
    void* stream_ptr,
    bool direct_gpu
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaError_t err = cudaSuccess;
    int n_elems = n_q * k_w;

    if (n_wr > 0 && wr_slots_gpu != nullptr) {
        err = cudaMemcpyAsync(pin_wr_slots, wr_slots_gpu, (size_t)n_wr * sizeof(int64_t), cudaMemcpyDeviceToHost, st);
        if (err != cudaSuccess) return (int)err;
        err = cudaMemcpyAsync(pin_wr_k, wr_k_gpu, (size_t)n_wr * tok_bytes, cudaMemcpyDeviceToHost, st);
        if (err != cudaSuccess) return (int)err;
        err = cudaMemcpyAsync(pin_wr_v, wr_v_gpu, (size_t)n_wr * tok_bytes, cudaMemcpyDeviceToHost, st);
        if (err != cudaSuccess) return (int)err;
    }
    const int32_t* t2r_cpu = nullptr;
    if (bt_rows > 1 && t2r_gpu != nullptr && pin_t2r != nullptr) {
        err = cudaMemcpyAsync(pin_t2r, t2r_gpu, (size_t)n_q * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        if (err != cudaSuccess) return (int)err;
        t2r_cpu = reinterpret_cast<const int32_t*>(pin_t2r);
    }
    err = cudaMemcpyAsync(pin_idx, idx_gpu, (size_t)n_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    if (err != cudaSuccess) return (int)err;

    // Single stream sync completes both the prior step's H2D/graph replay and this step's D2H.
    err = cudaStreamSynchronize(st);
    if (err != cudaSuccess) return (int)err;

    int rc = p12_qsa_decode_step_bt_impl(
        n_wr > 0 ? reinterpret_cast<const int64_t*>(pin_wr_slots) : nullptr,
        n_wr > 0 ? reinterpret_cast<const uint8_t*>(pin_wr_k) : nullptr,
        n_wr > 0 ? reinterpret_cast<const uint8_t*>(pin_wr_v) : nullptr,
        n_wr,
        reinterpret_cast<const int32_t*>(pin_idx),
        n_q,
        k_w,
        bt_cpu,
        bt_rows,
        bt_cols,
        bt_stride,
        t2r_cpu,
        page_size,
        span_size,
        spans_per_block,
        n_gpu,
        n_cpu,
        n_gpu_spans,
        max_pspans,
        n_slots,
        pspan_to_slot,
        slot_to_pspan,
        slot_stamp,
        step_id,
        clock_hand_io,
        cpu_kv,
        blk_bytes,
        kv_plane_bytes,
        span_bytes,
        tok_bytes,
        reinterpret_cast<uint8_t*>(pin_kv_out),
        reinterpret_cast<int32_t*>(pin_meta_out),
        pspan_tmp,
        scratch_miss_pspans,
        scratch_cpu_miss_pspans,
        scratch_gpu_src,
        scratch_gpu_dst,
        out_counts,
        direct_gpu
    );
    if (rc != 0) return -1;

    int n_cpu_miss = out_counts[0];
    int n_gpu_miss = out_counts[1];
    int meta_len = n_elems + n_cpu_miss + 2 * n_gpu_miss;

    err = cudaMemcpyAsync(gpu_meta, pin_meta_out, (size_t)meta_len * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    if (err != cudaSuccess) return (int)err;
    if (n_cpu_miss > 0) {
        err = cudaMemcpyAsync(gpu_stage_kv, pin_kv_out, (size_t)n_cpu_miss * (span_bytes << 1), cudaMemcpyHostToDevice, st);
        if (err != cudaSuccess) return (int)err;
    }
    int total = n_cpu_miss + n_gpu_miss;
    if (total > 0) {
        const int32_t* meta_base = reinterpret_cast<const int32_t*>(gpu_meta);
        const int32_t* cpu_dst = meta_base + n_elems;
        const int32_t* gpu_src = meta_base + n_elems + n_cpu_miss;
        const int32_t* gpu_dst = meta_base + n_elems + n_cpu_miss + n_gpu_miss;
        p12_qsa_span_update_kernel<<<total, 128, 0, st>>>(
            reinterpret_cast<const uint8_t*>(gpu_stage_kv),
            reinterpret_cast<const uint8_t*>(gpu_kv),
            reinterpret_cast<uint8_t*>(hot_kv),
            cpu_dst,
            gpu_src,
            gpu_dst,
            n_cpu_miss,
            n_gpu_miss,
            spans_per_block,
            blk_bytes,
            kv_plane_bytes,
            span_bytes
        );
        return p12_kv_check_launch("p12_qsa_bridge_cuda");
    }
    return 0;
}


int p12_qsa_bridge_cuda(
    const void* wr_slots_gpu, const void* wr_k_gpu, const void* wr_v_gpu, int n_wr,
    const void* idx_gpu, int n_q, int k_w, const void* t2r_gpu,
    const int32_t* bt_cpu, int bt_rows, int bt_cols, int bt_stride,
    int page_size, int span_size, int spans_per_block,
    int n_gpu, int n_cpu, int n_gpu_spans, int max_pspans, int n_slots,
    int32_t* pspan_to_slot, int32_t* slot_to_pspan, uint32_t* slot_stamp,
    uint32_t step_id, int32_t* clock_hand_io,
    const void* gpu_kv, uint8_t* cpu_kv, void* hot_kv,
    size_t blk_bytes, size_t kv_plane_bytes, size_t span_bytes, size_t tok_bytes,
    void* pin_wr_slots, void* pin_wr_k, void* pin_wr_v, void* pin_idx, void* pin_t2r,
    void* pin_kv_out, void* pin_meta_out, void* gpu_stage_kv, void* gpu_meta,
    int32_t* pspan_tmp, int32_t* scratch_miss_pspans, int32_t* scratch_cpu_miss_pspans,
    int32_t* scratch_gpu_src, int32_t* scratch_gpu_dst, int32_t* out_counts, void* stream_ptr
) {
    return p12_qsa_bridge_cuda_impl(
        wr_slots_gpu, wr_k_gpu, wr_v_gpu, n_wr, idx_gpu, n_q, k_w, t2r_gpu,
        bt_cpu, bt_rows, bt_cols, bt_stride, page_size, span_size, spans_per_block,
        n_gpu, n_cpu, n_gpu_spans, max_pspans, n_slots, pspan_to_slot, slot_to_pspan,
        slot_stamp, step_id, clock_hand_io, gpu_kv, cpu_kv, hot_kv,
        blk_bytes, kv_plane_bytes, span_bytes, tok_bytes,
        pin_wr_slots, pin_wr_k, pin_wr_v, pin_idx, pin_t2r,
        pin_kv_out, pin_meta_out, gpu_stage_kv, gpu_meta,
        pspan_tmp, scratch_miss_pspans, scratch_cpu_miss_pspans,
        scratch_gpu_src, scratch_gpu_dst, out_counts, stream_ptr, false);
}

int p12_qsa_bridge_cuda_direct(
    const void* wr_slots_gpu, const void* wr_k_gpu, const void* wr_v_gpu, int n_wr,
    const void* idx_gpu, int n_q, int k_w, const void* t2r_gpu,
    const int32_t* bt_cpu, int bt_rows, int bt_cols, int bt_stride,
    int page_size, int span_size, int spans_per_block,
    int n_gpu, int n_cpu, int n_gpu_spans, int max_pspans, int n_slots,
    int32_t* pspan_to_slot, int32_t* slot_to_pspan, uint32_t* slot_stamp,
    uint32_t step_id, int32_t* clock_hand_io,
    const void* gpu_kv, uint8_t* cpu_kv, void* hot_kv,
    size_t blk_bytes, size_t kv_plane_bytes, size_t span_bytes, size_t tok_bytes,
    void* pin_wr_slots, void* pin_wr_k, void* pin_wr_v, void* pin_idx, void* pin_t2r,
    void* pin_kv_out, void* pin_meta_out, void* gpu_stage_kv, void* gpu_meta,
    int32_t* pspan_tmp, int32_t* scratch_miss_pspans, int32_t* scratch_cpu_miss_pspans,
    int32_t* scratch_gpu_src, int32_t* scratch_gpu_dst, int32_t* out_counts, void* stream_ptr
) {
    return p12_qsa_bridge_cuda_impl(
        wr_slots_gpu, wr_k_gpu, wr_v_gpu, n_wr, idx_gpu, n_q, k_w, t2r_gpu,
        bt_cpu, bt_rows, bt_cols, bt_stride, page_size, span_size, spans_per_block,
        n_gpu, n_cpu, n_gpu_spans, max_pspans, n_slots, pspan_to_slot, slot_to_pspan,
        slot_stamp, step_id, clock_hand_io, gpu_kv, cpu_kv, hot_kv,
        blk_bytes, kv_plane_bytes, span_bytes, tok_bytes,
        pin_wr_slots, pin_wr_k, pin_wr_v, pin_idx, pin_t2r,
        pin_kv_out, pin_meta_out, gpu_stage_kv, gpu_meta,
        pspan_tmp, scratch_miss_pspans, scratch_cpu_miss_pspans,
        scratch_gpu_src, scratch_gpu_dst, out_counts, stream_ptr, true);
}


void p12_shm_publish(uint64_t* hdr, uint64_t seq) {
    if (hdr) p12_shm_publish_impl(hdr, seq);
}

void p12_shm_wait(const uint64_t* hdr, uint64_t seq) {
    if (hdr) p12_shm_wait_impl(hdr, seq);
}

void* p12_shm_mmap_aligned(int fd, size_t len, int advise_hugepage) {
#ifdef __linux__
    if (fd < 0 || len == 0) return nullptr;
    constexpr size_t kAlign = 2u << 20;  // 2 MiB PMD alignment for tmpfs THP
    long pg_l = sysconf(_SC_PAGESIZE);
    size_t pg = (pg_l > 0) ? static_cast<size_t>(pg_l) : 4096u;
    size_t mapped_span = (len + pg - 1u) & ~(pg - 1u);
    size_t res_len = mapped_span + kAlign;
    void* res = mmap(nullptr, res_len, PROT_NONE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (res == MAP_FAILED) {
        void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) return nullptr;
#ifdef MADV_HUGEPAGE
        if (advise_hugepage) madvise(p, len, MADV_HUGEPAGE);
#endif
        return p;
    }
    uintptr_t base = reinterpret_cast<uintptr_t>(res);
    uintptr_t aligned = (base + kAlign - 1u) & ~(kAlign - 1u);
    void* p = mmap(reinterpret_cast<void*>(aligned), len,
                   PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
    if (p == MAP_FAILED) {
        munmap(res, res_len);
        p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) return nullptr;
#ifdef MADV_HUGEPAGE
        if (advise_hugepage) madvise(p, len, MADV_HUGEPAGE);
#endif
        return p;
    }
    size_t lead = static_cast<size_t>(aligned - base);
    if (lead > 0) munmap(res, lead);
    size_t tail_off = lead + mapped_span;
    if (tail_off < res_len) {
        munmap(reinterpret_cast<void*>(base + tail_off), res_len - tail_off);
    }
#ifdef MADV_HUGEPAGE
    if (advise_hugepage) {
        madvise(p, len, MADV_HUGEPAGE);
    }
#endif
    return p;
#else
    (void)fd;
    (void)len;
    (void)advise_hugepage;
    return nullptr;
#endif
}

void p12_shm_munmap(void* ptr, size_t len) {
#ifdef __linux__
    if (ptr != nullptr && len > 0) {
        munmap(ptr, len);
    }
#else
    (void)ptr;
    (void)len;
#endif
}

void p12_ovf_pack_slots_cpu(
    const void* src_k,
    const void* src_v,
    uint8_t* cpu_kv_p12,
    const int64_t* b_cpu,
    const int64_t* o_cpu,
    int n_tok,
    int page_size,
    int elem_dim,
    int p12_tok_bytes,
    int is_bf16
) {
    if (n_tok <= 0) return;
    size_t plane_bytes = (size_t)page_size * (size_t)p12_tok_bytes;
    size_t blk_bytes = plane_bytes << 1;
    const uint16_t* sk = reinterpret_cast<const uint16_t*>(src_k);
    const uint16_t* sv = reinterpret_cast<const uint16_t*>(src_v);
    for (int i = 0; i < n_tok; ++i) {
        int64_t b = b_cpu[i];
        int64_t o = o_cpu[i];
        if (b < 0 || o < 0 || o >= page_size) continue;
        uint8_t* dst = cpu_kv_p12 + (size_t)b * blk_bytes + (size_t)o * (size_t)p12_tok_bytes;
        p12_ovf_pack_vec_cpu(sk + (size_t)i * (size_t)elem_dim, dst, elem_dim, is_bf16);
        p12_ovf_pack_vec_cpu(sv + (size_t)i * (size_t)elem_dim, dst + plane_bytes, elem_dim, is_bf16);
    }
}

void p12_ovf_unpack_blocks_cpu(
    const uint8_t* cpu_kv_p12,
    void* dst_raw,
    const int64_t* blk_ids,
    int n_blks,
    int page_size,
    int elem_dim,
    int p12_tok_bytes,
    int is_bf16
) {
    if (n_blks <= 0) return;
    size_t src_plane = (size_t)page_size * (size_t)p12_tok_bytes;
    size_t src_blk = src_plane << 1;
    size_t dst_plane = (size_t)page_size * (size_t)elem_dim;
    size_t dst_blk = dst_plane << 1;
    uint16_t* dst = reinterpret_cast<uint16_t*>(dst_raw);
    for (int bi = 0; bi < n_blks; ++bi) {
        int64_t b = blk_ids[bi];
        const uint8_t* sb = cpu_kv_p12 + (size_t)b * src_blk;
        uint16_t* db = dst + (size_t)bi * dst_blk;
        for (int t = 0; t < page_size; ++t) {
            p12_ovf_unpack_vec_cpu(sb + (size_t)t * (size_t)p12_tok_bytes,
                                   db + (size_t)t * (size_t)elem_dim, elem_dim, is_bf16);
            p12_ovf_unpack_vec_cpu(sb + src_plane + (size_t)t * (size_t)p12_tok_bytes,
                                   db + dst_plane + (size_t)t * (size_t)elem_dim, elem_dim, is_bf16);
        }
    }
}

int p12_qsa_span_update_p12_cuda(
    const void* stage_p12,
    const void* gpu_kv,
    void* hot_kv,
    const int32_t* cpu_dst_slots,
    const int32_t* gpu_src_pspans,
    const int32_t* gpu_dst_slots,
    int n_cpu_miss,
    int n_gpu_miss,
    int spans_per_block,
    int span_size,
    int elem_dim,
    int is_bf16,
    size_t cpu_span_bytes,
    size_t cpu_tok_bytes,
    size_t blk_bytes,
    size_t kv_plane_bytes,
    size_t span_bytes,
    void* stream_ptr
) {
    int total = n_cpu_miss + n_gpu_miss;
    if (total <= 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (is_bf16) {
        p12_qsa_span_update_p12_kernel<true><<<total, 256, 0, st>>>(
            reinterpret_cast<const uint8_t*>(stage_p12),
            reinterpret_cast<const uint8_t*>(gpu_kv),
            reinterpret_cast<uint8_t*>(hot_kv),
            cpu_dst_slots, gpu_src_pspans, gpu_dst_slots,
            n_cpu_miss, n_gpu_miss, spans_per_block, span_size, elem_dim,
            cpu_span_bytes, cpu_tok_bytes, blk_bytes, kv_plane_bytes, span_bytes);
    } else {
        p12_qsa_span_update_p12_kernel<false><<<total, 256, 0, st>>>(
            reinterpret_cast<const uint8_t*>(stage_p12),
            reinterpret_cast<const uint8_t*>(gpu_kv),
            reinterpret_cast<uint8_t*>(hot_kv),
            cpu_dst_slots, gpu_src_pspans, gpu_dst_slots,
            n_cpu_miss, n_gpu_miss, spans_per_block, span_size, elem_dim,
            cpu_span_bytes, cpu_tok_bytes, blk_bytes, kv_plane_bytes, span_bytes);
    }
    return p12_kv_check_launch("p12_qsa_span_update_p12_cuda");
}

int p12_qsa_decode_step_bt_ext(
    const int64_t* wr_slots, const uint8_t* wr_k, const uint8_t* wr_v, int n_wr,
    const int32_t* idx_in, int n_q, int k_w,
    const int32_t* bt_cpu, int bt_rows, int bt_cols, int bt_stride, const int32_t* t2r_in,
    int page_size, int span_size, int spans_per_block,
    int n_gpu, int n_cpu, int n_gpu_spans, int max_pspans, int n_slots,
    int32_t* pspan_to_slot, int32_t* slot_to_pspan, uint32_t* slot_stamp,
    uint32_t step_id, int32_t* clock_hand_io,
    uint8_t* cpu_kv,
    size_t cpu_blk_bytes, size_t cpu_plane_bytes, size_t cpu_span_bytes,
    size_t cpu_tok_bytes, size_t raw_tok_bytes,
    uint8_t* pin_kv_out, int32_t* meta_out,
    int32_t* pspan_tmp, int32_t* scratch_miss_pspans, int32_t* scratch_cpu_miss_pspans,
    int32_t* scratch_gpu_src, int32_t* scratch_gpu_dst, int32_t* out_counts,
    int direct_gpu, int p12_elem_dim, int is_bf16,
    uint64_t* shm_hdr, int shm_role, uint64_t* shm_seq
) {
    return p12_qsa_decode_step_bt_impl(
        wr_slots, wr_k, wr_v, n_wr, idx_in, n_q, k_w,
        bt_cpu, bt_rows, bt_cols, bt_stride, t2r_in,
        page_size, span_size, spans_per_block,
        n_gpu, n_cpu, n_gpu_spans, max_pspans, n_slots,
        pspan_to_slot, slot_to_pspan, slot_stamp, step_id, clock_hand_io,
        cpu_kv, cpu_blk_bytes, cpu_plane_bytes, cpu_span_bytes, raw_tok_bytes,
        pin_kv_out, meta_out, pspan_tmp, scratch_miss_pspans, scratch_cpu_miss_pspans,
        scratch_gpu_src, scratch_gpu_dst, out_counts,
        direct_gpu != 0, p12_elem_dim, is_bf16, cpu_tok_bytes, shm_hdr, shm_role, shm_seq);
}

int p12_qsa_bridge_cuda_ext(
    const void* wr_slots_gpu, const void* wr_k_gpu, const void* wr_v_gpu, int n_wr,
    const void* idx_gpu, int n_q, int k_w, const void* t2r_gpu,
    const int32_t* bt_cpu, int bt_rows, int bt_cols, int bt_stride,
    int page_size, int span_size, int spans_per_block,
    int n_gpu, int n_cpu, int n_gpu_spans, int max_pspans, int n_slots,
    int32_t* pspan_to_slot, int32_t* slot_to_pspan, uint32_t* slot_stamp,
    uint32_t step_id, int32_t* clock_hand_io,
    const void* gpu_kv, uint8_t* cpu_kv, void* hot_kv,
    size_t blk_bytes, size_t kv_plane_bytes, size_t span_bytes, size_t tok_bytes,
    size_t cpu_blk_bytes, size_t cpu_plane_bytes, size_t cpu_span_bytes, size_t cpu_tok_bytes,
    void* pin_wr_slots, void* pin_wr_k, void* pin_wr_v, void* pin_idx, void* pin_t2r,
    void* pin_kv_out, void* pin_meta_out, void* gpu_stage_kv, void* gpu_meta,
    int32_t* pspan_tmp, int32_t* scratch_miss_pspans, int32_t* scratch_cpu_miss_pspans,
    int32_t* scratch_gpu_src, int32_t* scratch_gpu_dst, int32_t* out_counts,
    void* stream_ptr,
    int direct_gpu, int p12_elem_dim, int is_bf16,
    uint64_t* shm_hdr, int shm_role, uint64_t* shm_seq
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaError_t err = cudaSuccess;
    int n_elems = n_q * k_w;

    if (n_wr > 0 && wr_slots_gpu != nullptr) {
        err = cudaMemcpyAsync(pin_wr_slots, wr_slots_gpu, (size_t)n_wr * sizeof(int64_t), cudaMemcpyDeviceToHost, st);
        if (err != cudaSuccess) return (int)err;
        if (shm_role != 2) {
            err = cudaMemcpyAsync(pin_wr_k, wr_k_gpu, (size_t)n_wr * tok_bytes, cudaMemcpyDeviceToHost, st);
            if (err != cudaSuccess) return (int)err;
            err = cudaMemcpyAsync(pin_wr_v, wr_v_gpu, (size_t)n_wr * tok_bytes, cudaMemcpyDeviceToHost, st);
            if (err != cudaSuccess) return (int)err;
        }
    }
    const int32_t* t2r_cpu = nullptr;
    if (bt_rows > 1 && t2r_gpu != nullptr && pin_t2r != nullptr) {
        err = cudaMemcpyAsync(pin_t2r, t2r_gpu, (size_t)n_q * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        if (err != cudaSuccess) return (int)err;
        t2r_cpu = reinterpret_cast<const int32_t*>(pin_t2r);
    }
    err = cudaMemcpyAsync(pin_idx, idx_gpu, (size_t)n_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    if (err != cudaSuccess) return (int)err;

    err = cudaStreamSynchronize(st);
    if (err != cudaSuccess) return (int)err;

    size_t c_blk = (p12_elem_dim > 0) ? cpu_blk_bytes : blk_bytes;
    size_t c_pln = (p12_elem_dim > 0) ? cpu_plane_bytes : kv_plane_bytes;
    size_t c_spn = (p12_elem_dim > 0) ? cpu_span_bytes : span_bytes;
    size_t c_tok = (p12_elem_dim > 0) ? cpu_tok_bytes : tok_bytes;

    int rc = p12_qsa_decode_step_bt_impl(
        n_wr > 0 ? reinterpret_cast<const int64_t*>(pin_wr_slots) : nullptr,
        (n_wr > 0 && shm_role != 2) ? reinterpret_cast<const uint8_t*>(pin_wr_k) : nullptr,
        (n_wr > 0 && shm_role != 2) ? reinterpret_cast<const uint8_t*>(pin_wr_v) : nullptr,
        n_wr,
        reinterpret_cast<const int32_t*>(pin_idx), n_q, k_w,
        bt_cpu, bt_rows, bt_cols, bt_stride, t2r_cpu,
        page_size, span_size, spans_per_block,
        n_gpu, n_cpu, n_gpu_spans, max_pspans, n_slots,
        pspan_to_slot, slot_to_pspan, slot_stamp, step_id, clock_hand_io,
        cpu_kv, c_blk, c_pln, c_spn, tok_bytes,
        reinterpret_cast<uint8_t*>(pin_kv_out),
        reinterpret_cast<int32_t*>(pin_meta_out),
        pspan_tmp, scratch_miss_pspans, scratch_cpu_miss_pspans,
        scratch_gpu_src, scratch_gpu_dst, out_counts,
        direct_gpu != 0, p12_elem_dim, is_bf16, c_tok, shm_hdr, shm_role, shm_seq
    );
    if (rc != 0) return -1;

    int n_cpu_miss = out_counts[0];
    int n_gpu_miss = out_counts[1];
    int meta_len = n_elems + n_cpu_miss + 2 * n_gpu_miss;

    err = cudaMemcpyAsync(gpu_meta, pin_meta_out, (size_t)meta_len * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    if (err != cudaSuccess) return (int)err;
    if (n_cpu_miss > 0) {
        err = cudaMemcpyAsync(gpu_stage_kv, pin_kv_out, (size_t)n_cpu_miss * (c_spn << 1), cudaMemcpyHostToDevice, st);
        if (err != cudaSuccess) return (int)err;
    }
    int total = n_cpu_miss + n_gpu_miss;
    if (total > 0) {
        const int32_t* meta_base = reinterpret_cast<const int32_t*>(gpu_meta);
        const int32_t* cpu_dst = meta_base + n_elems;
        const int32_t* gpu_src = meta_base + n_elems + n_cpu_miss;
        const int32_t* gpu_dst = meta_base + n_elems + n_cpu_miss + n_gpu_miss;
        if (p12_elem_dim > 0) {
            return p12_qsa_span_update_p12_cuda(
                gpu_stage_kv, gpu_kv, hot_kv,
                cpu_dst, gpu_src, gpu_dst,
                n_cpu_miss, n_gpu_miss, spans_per_block, span_size, p12_elem_dim, is_bf16,
                c_spn, c_tok, blk_bytes, kv_plane_bytes, span_bytes, stream_ptr);
        }
        p12_qsa_span_update_kernel<<<total, 128, 0, st>>>(
            reinterpret_cast<const uint8_t*>(gpu_stage_kv),
            reinterpret_cast<const uint8_t*>(gpu_kv),
            reinterpret_cast<uint8_t*>(hot_kv),
            cpu_dst, gpu_src, gpu_dst,
            n_cpu_miss, n_gpu_miss, spans_per_block,
            blk_bytes, kv_plane_bytes, span_bytes);
        return p12_kv_check_launch("p12_qsa_bridge_cuda_ext");
    }
    return 0;
}


void p12_ovf_gather_blocks_cpu(
    const uint8_t* cpu_kv_p12,
    uint8_t* dst_p12,
    const int64_t* blk_ids,
    int n_blks,
    size_t p12_blk_bytes
) {
    for (int i = 0; i < n_blks; ++i) {
        if (i + 2 < n_blks) {
            const uint8_t* np = cpu_kv_p12 + (size_t)blk_ids[i + 2] * p12_blk_bytes;
            for (size_t pf = 0; pf < p12_blk_bytes; pf += 512) __builtin_prefetch(np + pf, 0, 1);
        }
        memcpy(dst_p12 + (size_t)i * p12_blk_bytes,
               cpu_kv_p12 + (size_t)blk_ids[i] * p12_blk_bytes,
               p12_blk_bytes);
    }
}

void p12_ovf_scatter_packed_cpu(
    const uint8_t* packed_kv,
    uint8_t* cpu_kv_p12,
    const int64_t* b_cpu,
    const int64_t* o_cpu,
    int n_tok,
    int page_size,
    int p12_tok_bytes
) {
    size_t plane_bytes = (size_t)page_size * (size_t)p12_tok_bytes;
    size_t blk_bytes = plane_bytes << 1;
    for (int i = 0; i < n_tok; ++i) {
        int64_t b = b_cpu[i];
        int64_t o = o_cpu[i];
        if (b < 0 || o < 0 || o >= page_size) continue;
        uint8_t* dst = cpu_kv_p12 + (size_t)b * blk_bytes + (size_t)o * (size_t)p12_tok_bytes;
        const uint8_t* src_k = packed_kv + (size_t)(2 * i) * (size_t)p12_tok_bytes;
        const uint8_t* src_v = src_k + (size_t)p12_tok_bytes;
        memcpy(dst, src_k, (size_t)p12_tok_bytes);
        memcpy(dst + plane_bytes, src_v, (size_t)p12_tok_bytes);
    }
}

int p12_ovf_pack_tokens_cuda(
    const void* src_k,
    const void* src_v,
    void* dst_p12,
    int n_tok,
    int elem_dim,
    int p12_tok_bytes,
    int is_bf16,
    void* stream_ptr
) {
    if (n_tok <= 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (is_bf16) {
        p12_ovf_pack_tokens_kernel<true><<<n_tok * 2, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(src_k),
            reinterpret_cast<const uint16_t*>(src_v),
            reinterpret_cast<uint8_t*>(dst_p12),
            n_tok, elem_dim, p12_tok_bytes);
    } else {
        p12_ovf_pack_tokens_kernel<false><<<n_tok * 2, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(src_k),
            reinterpret_cast<const uint16_t*>(src_v),
            reinterpret_cast<uint8_t*>(dst_p12),
            n_tok, elem_dim, p12_tok_bytes);
    }
    return p12_kv_check_launch("p12_ovf_pack_tokens_cuda");
}

int p12_ovf_unpack_blocks_cuda(
    const void* src_p12,
    void* dst_kv,
    int n_blks,
    int page_size,
    int elem_dim,
    int p12_tok_bytes,
    int is_bf16,
    void* stream_ptr
) {
    if (n_blks <= 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (is_bf16) {
        p12_ovf_unpack_blocks_kernel<true><<<n_blks * 2, 256, 0, st>>>(
            reinterpret_cast<const uint8_t*>(src_p12),
            reinterpret_cast<uint16_t*>(dst_kv),
            n_blks, page_size, elem_dim, p12_tok_bytes);
    } else {
        p12_ovf_unpack_blocks_kernel<false><<<n_blks * 2, 256, 0, st>>>(
            reinterpret_cast<const uint8_t*>(src_p12),
            reinterpret_cast<uint16_t*>(dst_kv),
            n_blks, page_size, elem_dim, p12_tok_bytes);
    }
    return p12_kv_check_launch("p12_ovf_unpack_blocks_cuda");
}

} // extern "C"
