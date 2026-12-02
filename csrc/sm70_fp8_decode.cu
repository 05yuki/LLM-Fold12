// SPDX-License-Identifier: Apache-2.0
// sm70_fp8_decode.cu: Native SM70 (Volta) FlashDecoding kernel for fp8_e5m2 KV cache.
//
// Exploits the exact IEEE/OCP bit layout identity between fp8_e5m2 (1s/5e/2m, bias 15)
// and IEEE fp16 (1s/5e/10m, bias 15): for ALL 256 byte values (normal, subnormal,
// +/-0, +/-Inf, NaN), fp16(b) == (uint16_t(b) << 8).
//
// Unpacking 4 fp8_e5m2 bytes packed in uint32_t w takes just two __byte_perm ops:
//   lo_h2 = __byte_perm(w, 0, 0x1404)  -> half2(fp16(b0), fp16(b1))
//   hi_h2 = __byte_perm(w, 0, 0x3424)  -> half2(fp16(b2), fp16(b3))
//
// Zero register spilling, zero __syncthreads() in the token loop, 100% coalesced
// 128-bit/64-bit HBM2 loads, SWA window clamped before splitting, CUDA-Graph safe.
//
// Build: nvcc -O3 -arch=sm_70 --shared -Xcompiler -fPIC sm70_fp8_decode.cu -o libsm70_fp8_decode.so

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float2 unpack_e5m2_lo(uint32_t w) {
    uint32_t h2_bits = __byte_perm(w, 0u, 0x1404u);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
}

__device__ __forceinline__ float2 unpack_e5m2_hi(uint32_t w) {
    uint32_t h2_bits = __byte_perm(w, 0u, 0x3424u);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

template <int HEAD_DIM, bool KV_FP16>
__global__ void sm70_fp8_decode_stage1_kernel(
    const void* __restrict__ q_raw,        // [num_seqs, num_q_heads, HEAD_DIM] (half or uint8 fp8_e5m2)
    const void* __restrict__ k_cache_raw,  // [num_blocks, block_size, num_kv_heads, HEAD_DIM]
    const void* __restrict__ v_cache_raw,  // [num_blocks, block_size, num_kv_heads, HEAD_DIM]
    const int32_t* __restrict__ block_table, // [num_seqs, bt_stride]
    const int32_t* __restrict__ seq_lens,  // [num_seqs]
    const float* __restrict__ q_scale_ptr, // scalar device pointer (or nullptr -> 1.0)
    const float* __restrict__ k_scale_ptr, // scalar device pointer (or nullptr -> 1.0)
    float* __restrict__ part_out,          // [num_seqs, num_q_heads, num_splits, HEAD_DIM]
    float* __restrict__ part_max,          // [num_seqs, num_q_heads, num_splits]
    float* __restrict__ part_sum,          // [num_seqs, num_q_heads, num_splits]
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1, int64_t k_s2,
    int64_t v_s0, int64_t v_s1, int64_t v_s2,
    int64_t bt_stride,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int sliding_window,
    int q_is_fp8,
    int q_len,
    float scale,
    float softcap
) {
    constexpr int ELEMS_PER_THREAD = HEAD_DIM / 32;  // 4 (D=128), 8 (D=256), 16 (D=512)
    constexpr int WORDS_PER_THREAD = ELEMS_PER_THREAD / 4; // 1, 2, 4

    const int flat_q = blockIdx.x;
    const int seq_idx = (q_len == 1) ? flat_q : (flat_q / q_len);
    const int q_pos = (q_len == 1) ? 0 : (flat_q - seq_idx * q_len);
    const int kv_head = blockIdx.y;
    const int split_idx = blockIdx.z;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int gqa_ratio = num_q_heads / num_kv_heads;
    if (warp >= gqa_ratio) return;
    const int q_head = kv_head * gqa_ratio + warp;

    const int seq_len = seq_lens[seq_idx] - (q_len - 1 - q_pos);
    const int win_lo = (sliding_window > 0 && seq_len > sliding_window)
                           ? (seq_len - sliding_window)
                           : 0;
    const int eff_len = seq_len - win_lo;
    const int tokens_per_split = (eff_len + num_splits - 1) / num_splits;
    const int t_start = win_lo + split_idx * tokens_per_split;
    const int t_end = min(seq_len, t_start + tokens_per_split);

    const int64_t stat_idx =
        (static_cast<int64_t>(flat_q) * num_q_heads + q_head) * num_splits + split_idx;
    if (t_start >= t_end) {
        if (lane == 0) {
            part_max[stat_idx] = -INFINITY;
            part_sum[stat_idx] = 0.0f;
        }
        return;
    }

    const float q_scale = (q_scale_ptr != nullptr) ? (*q_scale_ptr) : 1.0f;
    const float k_scale = (!KV_FP16 && k_scale_ptr != nullptr) ? (*k_scale_ptr) : 1.0f;
    const float eff_scale = scale * q_scale * k_scale;

    // Load Q into registers and pre-multiply by eff_scale.
    float q_reg[ELEMS_PER_THREAD];
    if (q_is_fp8) {
        const uint8_t* qp =
            reinterpret_cast<const uint8_t*>(q_raw) + flat_q * q_s0 + q_head * q_s1 + lane * ELEMS_PER_THREAD;
        #pragma unroll
        for (int w = 0; w < WORDS_PER_THREAD; ++w) {
            uint32_t qw = *reinterpret_cast<const uint32_t*>(qp + w * 4);
            float2 lo = unpack_e5m2_lo(qw);
            float2 hi = unpack_e5m2_hi(qw);
            q_reg[w * 4 + 0] = lo.x * eff_scale;
            q_reg[w * 4 + 1] = lo.y * eff_scale;
            q_reg[w * 4 + 2] = hi.x * eff_scale;
            q_reg[w * 4 + 3] = hi.y * eff_scale;
        }
    } else {
        const __half* qp =
            reinterpret_cast<const __half*>(q_raw) + flat_q * q_s0 + q_head * q_s1 + lane * ELEMS_PER_THREAD;
        #pragma unroll
        for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
            q_reg[i] = __half2float(qp[i]) * eff_scale;
        }
    }

    float acc[ELEMS_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        acc[i] = 0.0f;
    }
    float m_val = -INFINITY;
    float l_val = 0.0f;

    const int32_t* bt_row = block_table + seq_idx * bt_stride;
    const int64_t k_head_off = kv_head * k_s2 + lane * ELEMS_PER_THREAD;
    const int64_t v_head_off = kv_head * v_s2 + lane * ELEMS_PER_THREAD;

    const bool use_softcap = (softcap > 0.0f);
    const float inv_softcap = use_softcap ? (1.0f / softcap) : 0.0f;

    for (int t = t_start; t < t_end; ++t) {
        const int blk_pos = t / block_size;
        const int blk_off = t - blk_pos * block_size;
        const int64_t phys_blk = static_cast<int64_t>(bt_row[blk_pos]);

        float dot = 0.0f;
        if constexpr (KV_FP16) {
            const __half* k_ptr =
                reinterpret_cast<const __half*>(k_cache_raw) + phys_blk * k_s0 + blk_off * k_s1 + k_head_off;
            #pragma unroll
            for (int w = 0; w < WORDS_PER_THREAD; ++w) {
                uint2 h2pair = *reinterpret_cast<const uint2*>(k_ptr + w * 4);
                float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&h2pair.x));
                float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&h2pair.y));
                dot = fmaf(q_reg[w * 4 + 0], lo.x, dot);
                dot = fmaf(q_reg[w * 4 + 1], lo.y, dot);
                dot = fmaf(q_reg[w * 4 + 2], hi.x, dot);
                dot = fmaf(q_reg[w * 4 + 3], hi.y, dot);
            }
        } else {
            const uint8_t* k_ptr =
                reinterpret_cast<const uint8_t*>(k_cache_raw) + phys_blk * k_s0 + blk_off * k_s1 + k_head_off;
            uint32_t kw[WORDS_PER_THREAD];
            if constexpr (WORDS_PER_THREAD == 4) {
                uint4 v4 = *reinterpret_cast<const uint4*>(k_ptr);
                kw[0] = v4.x; kw[1] = v4.y; kw[2] = v4.z; kw[3] = v4.w;
            } else if constexpr (WORDS_PER_THREAD == 2) {
                uint2 v2 = *reinterpret_cast<const uint2*>(k_ptr);
                kw[0] = v2.x; kw[1] = v2.y;
            } else {
                kw[0] = *reinterpret_cast<const uint32_t*>(k_ptr);
            }
            #pragma unroll
            for (int w = 0; w < WORDS_PER_THREAD; ++w) {
                float2 lo = unpack_e5m2_lo(kw[w]);
                float2 hi = unpack_e5m2_hi(kw[w]);
                dot = fmaf(q_reg[w * 4 + 0], lo.x, dot);
                dot = fmaf(q_reg[w * 4 + 1], lo.y, dot);
                dot = fmaf(q_reg[w * 4 + 2], hi.x, dot);
                dot = fmaf(q_reg[w * 4 + 3], hi.y, dot);
            }
        }
        dot = warp_sum(dot);
        if (use_softcap) {
            dot = tanhf(dot * inv_softcap) * softcap;
        }

        const float new_m = fmaxf(m_val, dot);
        const float alpha = __expf(m_val - new_m);
        const float p = __expf(dot - new_m);
        l_val = l_val * alpha + p;
        m_val = new_m;

        if constexpr (KV_FP16) {
            const __half* v_ptr =
                reinterpret_cast<const __half*>(v_cache_raw) + phys_blk * v_s0 + blk_off * v_s1 + v_head_off;
            #pragma unroll
            for (int w = 0; w < WORDS_PER_THREAD; ++w) {
                uint2 h2pair = *reinterpret_cast<const uint2*>(v_ptr + w * 4);
                float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&h2pair.x));
                float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&h2pair.y));
                acc[w * 4 + 0] = fmaf(p, lo.x, acc[w * 4 + 0] * alpha);
                acc[w * 4 + 1] = fmaf(p, lo.y, acc[w * 4 + 1] * alpha);
                acc[w * 4 + 2] = fmaf(p, hi.x, acc[w * 4 + 2] * alpha);
                acc[w * 4 + 3] = fmaf(p, hi.y, acc[w * 4 + 3] * alpha);
            }
        } else {
            const uint8_t* v_ptr =
                reinterpret_cast<const uint8_t*>(v_cache_raw) + phys_blk * v_s0 + blk_off * v_s1 + v_head_off;
            uint32_t vw[WORDS_PER_THREAD];
            if constexpr (WORDS_PER_THREAD == 4) {
                uint4 v4 = *reinterpret_cast<const uint4*>(v_ptr);
                vw[0] = v4.x; vw[1] = v4.y; vw[2] = v4.z; vw[3] = v4.w;
            } else if constexpr (WORDS_PER_THREAD == 2) {
                uint2 v2 = *reinterpret_cast<const uint2*>(v_ptr);
                vw[0] = v2.x; vw[1] = v2.y;
            } else {
                vw[0] = *reinterpret_cast<const uint32_t*>(v_ptr);
            }
            #pragma unroll
            for (int w = 0; w < WORDS_PER_THREAD; ++w) {
                float2 lo = unpack_e5m2_lo(vw[w]);
                float2 hi = unpack_e5m2_hi(vw[w]);
                acc[w * 4 + 0] = fmaf(p, lo.x, acc[w * 4 + 0] * alpha);
                acc[w * 4 + 1] = fmaf(p, lo.y, acc[w * 4 + 1] * alpha);
                acc[w * 4 + 2] = fmaf(p, hi.x, acc[w * 4 + 2] * alpha);
                acc[w * 4 + 3] = fmaf(p, hi.y, acc[w * 4 + 3] * alpha);
            }
        }
    }

    if (lane == 0) {
        part_max[stat_idx] = m_val;
        part_sum[stat_idx] = l_val;
    }
    float* out_dst = part_out + stat_idx * HEAD_DIM + lane * ELEMS_PER_THREAD;
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        out_dst[i] = acc[i];
    }
}

template <int HEAD_DIM>
__global__ void sm70_fp8_decode_stage2_kernel(
    const float* __restrict__ part_out,    // [num_seqs, num_q_heads, num_splits, HEAD_DIM]
    const float* __restrict__ part_max,    // [num_seqs, num_q_heads, num_splits]
    const float* __restrict__ part_sum,    // [num_seqs, num_q_heads, num_splits]
    const float* __restrict__ v_scale_ptr, // scalar device pointer (or nullptr -> 1.0)
    __half* __restrict__ out,              // [num_seqs, num_q_heads, HEAD_DIM]
    int64_t o_s0, int64_t o_s1,
    int num_q_heads,
    int num_splits
) {
    const int seq_idx = blockIdx.x;
    const int q_head = blockIdx.y;
    const int tid = threadIdx.x;

    const int64_t base_stat =
        (static_cast<int64_t>(seq_idx) * num_q_heads + q_head) * num_splits;

    __shared__ float s_weight[128];
    __shared__ int s_active[128];
    __shared__ int s_n_active;
    __shared__ float s_inv_sum;
    __shared__ float s_gmax;
    __shared__ float s_wred[8];

    // Parallel max across splits (num_splits <= 128, blockDim.x >= 128).
    float my_m = (tid < num_splits) ? part_max[base_stat + tid] : -INFINITY;
    float my_l = (tid < num_splits) ? part_sum[base_stat + tid] : 0.0f;
    float m_red = my_m;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m_red = fmaxf(m_red, __shfl_down_sync(0xffffffffu, m_red, o));
    }
    if (lane == 0) s_wred[wid] = m_red;
    __syncthreads();
    if (wid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float v = (lane < nw) ? s_wred[lane] : -INFINITY;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        }
        if (lane == 0) s_gmax = v;
    }
    __syncthreads();

    const float g_max = s_gmax;
    float my_w = (tid < num_splits && my_l > 0.0f && isfinite(my_m)) ? __expf(my_m - g_max) : 0.0f;
    if (tid < num_splits) s_weight[tid] = my_w;
    float l_red = (tid < num_splits) ? (my_l * my_w) : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        l_red += __shfl_down_sync(0xffffffffu, l_red, o);
    }
    if (lane == 0) s_wred[wid] = l_red;
    __syncthreads();
    if (tid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float g_sum = 0.0f;
        for (int i = 0; i < nw; ++i) g_sum += s_wred[i];
        float v_scale = (v_scale_ptr != nullptr) ? (*v_scale_ptr) : 1.0f;
        s_inv_sum = (g_sum > 0.0f) ? (v_scale / g_sum) : 0.0f;
        int na = 0;
        for (int s = 0; s < num_splits; ++s) {
            if (s_weight[s] != 0.0f) {
                s_active[na] = s;
                s_weight[na] = s_weight[s];
                ++na;
            }
        }
        s_n_active = na;
    }
    __syncthreads();

    const float inv_sum = s_inv_sum;
    const int n_active = s_n_active;
    const float* po_base = part_out + base_stat * HEAD_DIM;
    __half* out_row = out + seq_idx * o_s0 + q_head * o_s1;

    for (int d = tid; d < HEAD_DIM; d += blockDim.x) {
        float sum = 0.0f;
        for (int a = 0; a < n_active; ++a) {
            sum = fmaf(po_base[static_cast<int64_t>(s_active[a]) * HEAD_DIM + d], s_weight[a], sum);
        }
        out_row[d] = __float2half(sum * inv_sum);
    }
}

extern "C" void sm70_fp8_decode_launch(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    const void* block_table,
    const void* seq_lens,
    const void* q_scale,
    const void* k_scale,
    const void* v_scale,
    void* part_out,
    void* part_max,
    void* part_sum,
    void* out,
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1, int64_t k_s2,
    int64_t v_s0, int64_t v_s1, int64_t v_s2,
    int64_t o_s0, int64_t o_s1,
    int64_t bt_stride,
    int num_seqs,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int num_splits,
    int sliding_window,
    int q_is_fp8,
    int kv_is_fp16,
    int q_len,
    float scale,
    float softcap,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int total_q = num_seqs * q_len;
    dim3 grid1(total_q, num_kv_heads, num_splits);
    dim3 block1(gqa_ratio * 32);
    dim3 grid2(total_q, num_q_heads);
    dim3 block2(head_dim <= 256 ? head_dim : 256);

#define DISPATCH_SM70_DECODE(HD, IS_FP16) \
    sm70_fp8_decode_stage1_kernel<HD, IS_FP16><<<grid1, block1, 0, stream>>>( \
        q, k_cache, v_cache, \
        reinterpret_cast<const int32_t*>(block_table), \
        reinterpret_cast<const int32_t*>(seq_lens), \
        reinterpret_cast<const float*>(q_scale), \
        reinterpret_cast<const float*>(k_scale), \
        reinterpret_cast<float*>(part_out), \
        reinterpret_cast<float*>(part_max), \
        reinterpret_cast<float*>(part_sum), \
        q_s0, q_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, bt_stride, \
        block_size, num_q_heads, num_kv_heads, num_splits, sliding_window, \
        q_is_fp8, q_len, scale, softcap \
    ); \
    sm70_fp8_decode_stage2_kernel<HD><<<grid2, block2, 0, stream>>>( \
        reinterpret_cast<const float*>(part_out), \
        reinterpret_cast<const float*>(part_max), \
        reinterpret_cast<const float*>(part_sum), \
        IS_FP16 ? nullptr : reinterpret_cast<const float*>(v_scale), \
        reinterpret_cast<__half*>(out), \
        o_s0, o_s1, num_q_heads, num_splits \
    );

    if (head_dim == 512) {
        if (kv_is_fp16) { DISPATCH_SM70_DECODE(512, true); }
        else { DISPATCH_SM70_DECODE(512, false); }
    } else if (head_dim == 256) {
        if (kv_is_fp16) { DISPATCH_SM70_DECODE(256, true); }
        else { DISPATCH_SM70_DECODE(256, false); }
    } else if (head_dim == 128) {
        if (kv_is_fp16) { DISPATCH_SM70_DECODE(128, true); }
        else { DISPATCH_SM70_DECODE(128, false); }
    }
#undef DISPATCH_SM70_DECODE
}
