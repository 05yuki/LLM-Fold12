// SPDX-License-Identifier: Apache-2.0
// p12_moe.cu: 12-bit exact lossless BF16 MoE kernels for SM70 and SM80..SM120.
//
// Decode fast path (1 <= M <= 16):
//   - Branchless 4-wide PRMT P12 LUT decode (p12_common.cuh) + 128-bit uint4 activation loads.
//   - FP16 path (SM70/SM75): chunked __hfma2 flushed to FP32 every 8 elements (2x Volta FMA rate,
//     0 extra accumulator registers, 0 spills, bit-identical between ungrouped and grouped).
//   - BF16 path (SM80..SM120): 4-wide PRMT decode + uint4 loads + native FP32 FMA.
//   - Adaptive lane geometry (32-lane w13 when H%512==0; 8-lane w2 when N<=128 or N==256),
//     L2::evict_first streaming loads (sm_90+), and Programmatic Dependent Launch (sm_90+).
#include "p12_common.cuh"
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
  return __uint_as_float((uint32_t)u << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint16_t decode_p12_u16_scalar(uint32_t b, uint32_t code, P12Lut4 lut) {
  uint32_t w = (code < 4u) ? lut.w0 : ((code < 8u) ? lut.w1 : ((code < 12u) ? lut.w2 : lut.w3));
  uint32_t e = (w >> ((code & 3u) << 3)) & 0xFFu;
  uint32_t bits = ((b & 0x80u) << 8) | (e << 7) | (b & 0x7Fu);
  return code == 15u ? (uint16_t)0 : (uint16_t)bits;
}

template <bool IS_BF16>
__device__ __forceinline__ float load_io1_f32(const uint16_t* p) {
  uint16_t u = p12_ld_ca_u16(p);
  if constexpr (IS_BF16) {
    return bf16_to_f32(u);
  } else {
    return __half2float(__ushort_as_half(u));
  }
}

template <bool IS_BF16>
__device__ __forceinline__ void store_io1(uint16_t* p, float v) {
  if constexpr (IS_BF16) {
    *p = f32_to_bf16_rn(v);
  } else {
    *p = __half_as_ushort(__float2half(v));
  }
}

__device__ __forceinline__ float apply_moe_act(float g, int act_type) {
  if (act_type == 0) {
    float g3 = g * g * g;
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * fmaf(0.044715f, g3, g)));
  }
  return g / (1.0f + __expf(-g));
}

// Chunked FP16x2 dot of 8 weights (4 __half2) with 8 activations (uint4), flushed to FP32.
__device__ __forceinline__ float dot8_h2_u4(
    __half2 w0, __half2 w1, __half2 w2, __half2 w3, uint4 xv, float acc) {
  const __half2* xh = reinterpret_cast<const __half2*>(&xv);
  __half2 ha = __hmul2(w0, xh[0]);
  ha = __hfma2(w1, xh[1], ha);
  ha = __hfma2(w2, xh[2], ha);
  ha = __hfma2(w3, xh[3], ha);
  const float2 fa = __half22float2(ha);
  return acc + (fa.x + fa.y);
}

// Exact FP32 dot of 8 decoded weights with 8 BF16 activations packed in uint4.
__device__ __forceinline__ float dot8_bf16_u4(
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7,
    uint4 xv, float acc) {
  acc = fmaf(w0, bf16_to_f32((uint16_t)(xv.x & 0xFFFFu)), acc);
  acc = fmaf(w1, bf16_to_f32((uint16_t)(xv.x >> 16)), acc);
  acc = fmaf(w2, bf16_to_f32((uint16_t)(xv.y & 0xFFFFu)), acc);
  acc = fmaf(w3, bf16_to_f32((uint16_t)(xv.y >> 16)), acc);
  acc = fmaf(w4, bf16_to_f32((uint16_t)(xv.z & 0xFFFFu)), acc);
  acc = fmaf(w5, bf16_to_f32((uint16_t)(xv.z >> 16)), acc);
  acc = fmaf(w6, bf16_to_f32((uint16_t)(xv.w & 0xFFFFu)), acc);
  acc = fmaf(w7, bf16_to_f32((uint16_t)(xv.w >> 16)), acc);
  return acc;
}

// ============================================================================
// 1. Ungrouped Decode Kernels (2-kernel fused MoE GEMV)
//    Adaptive lane geometry + PRMT decode + chunked HFMA2 + uint4 loads + PDL
// ============================================================================
template <bool IS_BF16, int LANES>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__global__ void __launch_bounds__(128, 4) k_p12_moe_w13_act_t(
#else
__global__ void __launch_bounds__(128, 8) k_p12_moe_w13_act_t(
#endif
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const uint8_t* __restrict__ exp_luts,
    const uint16_t* __restrict__ x,
    const int* __restrict__ topk_ids,
    uint16_t* __restrict__ mid,
    int E,
    int N,
    int H,
    int top_k,
    int act_type) {
  constexpr int ROWS_PER_CTA = 128 / LANES;
  const int sub = threadIdx.x / LANES;
  const int lane = threadIdx.x & (LANES - 1);
  const int r = blockIdx.x * ROWS_PER_CTA + sub;
  if (r >= N) return;
  const int k = blockIdx.y;
  const int m = blockIdx.z;

  p12_pdl_wait();
  const int e = p12_ld_ca_i32(topk_ids + m * top_k + k);
  if ((unsigned)e >= (unsigned)E) {
    if (lane == 0) mid[(size_t)(m * top_k + k) * N + r] = 0u;
    p12_pdl_trigger();
    return;
  }

  const P12Lut4 lut = p12_load_expert_lut4(exp_luts, e);
  const int r_g = (e * 2 * N) + r;
  const int r_u = r_g + N;
  const int n16 = H >> 4;

  const uint4* ag = reinterpret_cast<const uint4*>(sm + (size_t)r_g * H);
  const uint2* eg = reinterpret_cast<const uint2*>(ex + (size_t)r_g * (H >> 1));
  const uint4* au = reinterpret_cast<const uint4*>(sm + (size_t)r_u * H);
  const uint2* eu = reinterpret_cast<const uint2*>(ex + (size_t)r_u * (H >> 1));
  const uint16_t* xm = x + (size_t)m * H;
  const uint4* x8 = reinterpret_cast<const uint4*>(xm);

  float acc_g = 0.f, acc_u = 0.f;
  for (int q = lane; q < n16; q += LANES) {
    const uint4 vg = p12_ld_stream_u4(ag + q);
    const uint2 cg = p12_ld_stream_u2(eg + q);
    const uint4 vu = p12_ld_stream_u4(au + q);
    const uint2 cu = p12_ld_stream_u2(eu + q);
    if (q + LANES >= n16) p12_pdl_trigger();
    const uint4 xv0 = p12_ld_ca_u4(x8 + (q << 1));
    const uint4 xv1 = p12_ld_ca_u4(x8 + (q << 1) + 1);
    if constexpr (!IS_BF16) {
      __half2 h0, h1, h2, h3;
      p12_decode4_h2(vg.x, cg.x & 0xFFFFu, lut, h0, h1);
      p12_decode4_h2(vg.y, cg.x >> 16, lut, h2, h3);
      acc_g = dot8_h2_u4(h0, h1, h2, h3, xv0, acc_g);
      p12_decode4_h2(vu.x, cu.x & 0xFFFFu, lut, h0, h1);
      p12_decode4_h2(vu.y, cu.x >> 16, lut, h2, h3);
      acc_u = dot8_h2_u4(h0, h1, h2, h3, xv0, acc_u);

      p12_decode4_h2(vg.z, cg.y & 0xFFFFu, lut, h0, h1);
      p12_decode4_h2(vg.w, cg.y >> 16, lut, h2, h3);
      acc_g = dot8_h2_u4(h0, h1, h2, h3, xv1, acc_g);
      p12_decode4_h2(vu.z, cu.y & 0xFFFFu, lut, h0, h1);
      p12_decode4_h2(vu.w, cu.y >> 16, lut, h2, h3);
      acc_u = dot8_h2_u4(h0, h1, h2, h3, xv1, acc_u);
    } else {
      float w0, w1, w2, w3, w4, w5, w6, w7;
      p12_decode4_f32(vg.x, cg.x & 0xFFFFu, lut, w0, w1, w2, w3);
      p12_decode4_f32(vg.y, cg.x >> 16, lut, w4, w5, w6, w7);
      acc_g = dot8_bf16_u4(w0, w1, w2, w3, w4, w5, w6, w7, xv0, acc_g);
      p12_decode4_f32(vu.x, cu.x & 0xFFFFu, lut, w0, w1, w2, w3);
      p12_decode4_f32(vu.y, cu.x >> 16, lut, w4, w5, w6, w7);
      acc_u = dot8_bf16_u4(w0, w1, w2, w3, w4, w5, w6, w7, xv0, acc_u);

      p12_decode4_f32(vg.z, cg.y & 0xFFFFu, lut, w0, w1, w2, w3);
      p12_decode4_f32(vg.w, cg.y >> 16, lut, w4, w5, w6, w7);
      acc_g = dot8_bf16_u4(w0, w1, w2, w3, w4, w5, w6, w7, xv1, acc_g);
      p12_decode4_f32(vu.z, cu.y & 0xFFFFu, lut, w0, w1, w2, w3);
      p12_decode4_f32(vu.w, cu.y >> 16, lut, w4, w5, w6, w7);
      acc_u = dot8_bf16_u4(w0, w1, w2, w3, w4, w5, w6, w7, xv1, acc_u);
    }
  }
  if (rowptr != nullptr) {
    const int esg = __ldg(rowptr + r_g), eeg = __ldg(rowptr + r_g + 1);
    for (int i = esg + lane; i < eeg; i += LANES) {
      acc_g = fmaf(__ldg(eval + i), load_io1_f32<IS_BF16>(xm + __ldg(ecol + i)), acc_g);
    }
    const int esu = __ldg(rowptr + r_u), eeu = __ldg(rowptr + r_u + 1);
    for (int i = esu + lane; i < eeu; i += LANES) {
      acc_u = fmaf(__ldg(eval + i), load_io1_f32<IS_BF16>(xm + __ldg(ecol + i)), acc_u);
    }
  }
#pragma unroll
  for (int o = LANES >> 1; o > 0; o >>= 1) {
    acc_g += __shfl_down_sync(0xffffffffu, acc_g, o, LANES);
    acc_u += __shfl_down_sync(0xffffffffu, acc_u, o, LANES);
  }
  if (lane == 0) {
    store_io1<IS_BF16>(mid + (size_t)(m * top_k + k) * N + r, apply_moe_act(acc_g, act_type) * acc_u);
  }
  p12_pdl_trigger();
}

template <bool IS_BF16, int LANES>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__global__ void __launch_bounds__(128, 6) k_p12_moe_w2_reduce_t(
#else
__global__ void __launch_bounds__(128, 8) k_p12_moe_w2_reduce_t(
#endif
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const uint8_t* __restrict__ exp_luts,
    const uint16_t* __restrict__ mid,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    uint16_t* __restrict__ out,
    int E,
    int H,
    int N,
    int top_k) {
  constexpr int ROWS_PER_CTA = 128 / LANES;
  const int sub = threadIdx.x / LANES;
  const int lane = threadIdx.x & (LANES - 1);
  const int r = blockIdx.x * ROWS_PER_CTA + sub;
  if (r >= H) return;
  const int m = blockIdx.y;
  const int n16 = N >> 4;

  p12_pdl_wait();

  float total = 0.f;
  for (int k = 0; k < top_k; ++k) {
    const int e = p12_ld_ca_i32(topk_ids + m * top_k + k);
    if ((unsigned)e >= (unsigned)E) continue;
    const float wt = p12_ld_ca_f32(topk_weights + m * top_k + k);
    const P12Lut4 lut = p12_load_expert_lut4(exp_luts, e);
    const int row_idx = e * H + r;
    const uint4* a16 = reinterpret_cast<const uint4*>(sm + (size_t)row_idx * N);
    const uint2* e16 = reinterpret_cast<const uint2*>(ex + (size_t)row_idx * (N >> 1));
    const uint16_t* mk = mid + (size_t)(m * top_k + k) * N;
    const uint4* m8 = reinterpret_cast<const uint4*>(mk);

    float acc = 0.f;
    for (int q = lane; q < n16; q += LANES) {
      const uint4 v4 = p12_ld_stream_u4(a16 + q);
      const uint2 c2 = p12_ld_stream_u2(e16 + q);
      const uint4 xv0 = p12_ld_ca_u4(m8 + (q << 1));
      const uint4 xv1 = p12_ld_ca_u4(m8 + (q << 1) + 1);
      if constexpr (!IS_BF16) {
        __half2 h0, h1, h2, h3;
        p12_decode4_h2(v4.x, c2.x & 0xFFFFu, lut, h0, h1);
        p12_decode4_h2(v4.y, c2.x >> 16, lut, h2, h3);
        acc = dot8_h2_u4(h0, h1, h2, h3, xv0, acc);
        p12_decode4_h2(v4.z, c2.y & 0xFFFFu, lut, h0, h1);
        p12_decode4_h2(v4.w, c2.y >> 16, lut, h2, h3);
        acc = dot8_h2_u4(h0, h1, h2, h3, xv1, acc);
      } else {
        float w0, w1, w2, w3, w4, w5, w6, w7;
        p12_decode4_f32(v4.x, c2.x & 0xFFFFu, lut, w0, w1, w2, w3);
        p12_decode4_f32(v4.y, c2.x >> 16, lut, w4, w5, w6, w7);
        acc = dot8_bf16_u4(w0, w1, w2, w3, w4, w5, w6, w7, xv0, acc);
        p12_decode4_f32(v4.z, c2.y & 0xFFFFu, lut, w0, w1, w2, w3);
        p12_decode4_f32(v4.w, c2.y >> 16, lut, w4, w5, w6, w7);
        acc = dot8_bf16_u4(w0, w1, w2, w3, w4, w5, w6, w7, xv1, acc);
      }
    }
    if (rowptr != nullptr) {
      const int es = __ldg(rowptr + row_idx), ee = __ldg(rowptr + row_idx + 1);
      for (int i = es + lane; i < ee; i += LANES) {
        acc = fmaf(__ldg(eval + i), load_io1_f32<IS_BF16>(mk + __ldg(ecol + i)), acc);
      }
    }
#pragma unroll
    for (int o = LANES >> 1; o > 0; o >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, o, LANES);
    }
    if (lane == 0) {
      total = fmaf(wt, acc, total);
    }
  }
  if (lane == 0) {
    store_io1<IS_BF16>(out + (size_t)m * H + r, total);
  }
}

// ============================================================================
// 2. Zero-Sync GPU Expert Grouping Kernels (CUDA-graph safe, zero host sync)
// ============================================================================
__global__ void __launch_bounds__(256, 1) k_p12_moe_group_build(
    const int* __restrict__ topk_ids,
    int n_pairs,
    int E,
    int* __restrict__ gexp,
    int* __restrict__ goff,
    int* __restrict__ gpairs,
    int* __restrict__ gcount,
    float* __restrict__ out_f32,
    int out_elems) {
  __shared__ int s_cnt[1024];
  __shared__ int s_wpos[1024];
  __shared__ int s_poff[8];
  __shared__ int s_eoff[8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (out_f32 != nullptr) {
    if ((out_elems & 3) == 0) {
      float4* o4 = reinterpret_cast<float4*>(out_f32);
      const int n4 = out_elems >> 2;
      const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int i = tid; i < n4; i += 256) {
        o4[i] = z4;
      }
    } else {
      for (int i = tid; i < out_elems; i += 256) {
        out_f32[i] = 0.f;
      }
    }
  }

  for (int e = tid; e < E; e += 256) {
    s_cnt[e] = 0;
  }
  __syncthreads();

  p12_pdl_wait();
  for (int i = tid; i < n_pairs; i += 256) {
    const int e = p12_ld_ca_i32(topk_ids + i);
    if ((unsigned)e < (unsigned)E) {
      atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  int tot_p = 0;
  int tot_e = 0;
  for (int base = 0; base < E; base += 256) {
    const int e = base + tid;
    const int cnt = (e < E) ? s_cnt[e] : 0;
    const int act = (cnt > 0) ? 1 : 0;
    int pin = cnt;
    int ein = act;
#pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
      const int up = __shfl_up_sync(0xffffffffu, pin, off);
      const int ue = __shfl_up_sync(0xffffffffu, ein, off);
      if (lane >= off) {
        pin += up;
        ein += ue;
      }
    }
    if (lane == 31) {
      s_poff[warp] = pin;
      s_eoff[warp] = ein;
    }
    __syncthreads();
    int pbase = 0;
    int ebase = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) {
        pbase += s_poff[w];
        ebase += s_eoff[w];
      }
    }
    const int p0 = tot_p + pbase + (pin - cnt);
    const int e0 = tot_e + ebase + (ein - act);
    if (e < E) {
      s_wpos[e] = p0;
      if (act) {
        gexp[e0] = e;
        goff[e0] = p0;
      }
    }
    int chunk_p = 0;
    int chunk_e = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      chunk_p += s_poff[w];
      chunk_e += s_eoff[w];
    }
    tot_p += chunk_p;
    tot_e += chunk_e;
    __syncthreads();
  }

  if (tid == 0) {
    goff[tot_e] = tot_p;
    *gcount = tot_e;
  }

  for (int i = tid; i < n_pairs; i += 256) {
    const int e = p12_ld_ca_i32(topk_ids + i);
    if ((unsigned)e < (unsigned)E) {
      const int pos = atomicAdd(&s_wpos[e], 1);
      gpairs[pos] = i;
    }
  }
  p12_pdl_trigger();
}

// Reads each active expert's w13 strictly ONCE per G_TILE=4 pair tile.
// Zero spills across sm_70..sm_120; bit-identical to ungrouped k_p12_moe_w13_act_t.
template <bool IS_BF16, int LANES>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__global__ void __launch_bounds__(128, 4) k_p12_moe_w13_grouped_t(
#else
__global__ void __launch_bounds__(128, 6) k_p12_moe_w13_grouped_t(
#endif
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const uint8_t* __restrict__ exp_luts,
    const uint16_t* __restrict__ x,
    const int* __restrict__ gcount,
    const int* __restrict__ gexp,
    const int* __restrict__ goff,
    const int* __restrict__ gpairs,
    uint16_t* __restrict__ mid,
    int N,
    int H,
    int top_k,
    int act_type) {
  p12_pdl_wait();
  const int ue = blockIdx.y;
  if (ue >= p12_ld_ca_i32(gcount)) {
    p12_pdl_trigger();
    return;
  }

  constexpr int ROWS_PER_CTA = 128 / LANES;
  const int tid = threadIdx.x;
  const int sub = tid / LANES;
  const int lane = tid & (LANES - 1);
  __shared__ int s_pr[4];
  __shared__ int s_tok[4];

  const int r = blockIdx.x * ROWS_PER_CTA + sub;
  const bool valid_r = (r < N);

  const int e = p12_ld_ca_i32(gexp + ue);
  const int pb = p12_ld_ca_i32(goff + ue);
  const int pe = p12_ld_ca_i32(goff + ue + 1);
  const P12Lut4 lut = p12_load_expert_lut4(exp_luts, e);

  const int r_g = (e * 2 * N) + r;
  const int r_u = r_g + N;
  const int n16 = H >> 4;
  const int h8 = H >> 3;
  const uint4* ag = reinterpret_cast<const uint4*>(sm + (size_t)r_g * H);
  const uint2* eg = reinterpret_cast<const uint2*>(ex + (size_t)r_g * (H >> 1));
  const uint4* au = reinterpret_cast<const uint4*>(sm + (size_t)r_u * H);
  const uint2* eu = reinterpret_cast<const uint2*>(ex + (size_t)r_u * (H >> 1));
  const uint4* x8_base = reinterpret_cast<const uint4*>(x);

  for (int g = pb; g < pe; g += 4) {
    const int ng = (pe - g < 4) ? (pe - g) : 4;
    const bool last_tile = (g + 4 >= pe);

    if (ng == 1) {
      if (!valid_r) continue;
      const int pr0 = p12_ld_ca_i32(gpairs + g);
      const int tok0 = pr0 / top_k;
      const uint16_t* xm = x + (size_t)tok0 * H;
      const uint4* x8 = reinterpret_cast<const uint4*>(xm);
      float acc_g = 0.f, acc_u = 0.f;
      for (int q = lane; q < n16; q += LANES) {
        const uint4 vg = p12_ld_stream_u4(ag + q);
        const uint2 cg = p12_ld_stream_u2(eg + q);
        const uint4 vu = p12_ld_stream_u4(au + q);
        const uint2 cu = p12_ld_stream_u2(eu + q);
        if (last_tile && q + LANES >= n16) p12_pdl_trigger();
        const uint4 xv0 = p12_ld_ca_u4(x8 + (q << 1));
        const uint4 xv1 = p12_ld_ca_u4(x8 + (q << 1) + 1);
        if constexpr (!IS_BF16) {
          __half2 h0, h1, h2, h3;
          p12_decode4_h2(vg.x, cg.x & 0xFFFFu, lut, h0, h1);
          p12_decode4_h2(vg.y, cg.x >> 16, lut, h2, h3);
          acc_g = dot8_h2_u4(h0, h1, h2, h3, xv0, acc_g);
          p12_decode4_h2(vu.x, cu.x & 0xFFFFu, lut, h0, h1);
          p12_decode4_h2(vu.y, cu.x >> 16, lut, h2, h3);
          acc_u = dot8_h2_u4(h0, h1, h2, h3, xv0, acc_u);

          p12_decode4_h2(vg.z, cg.y & 0xFFFFu, lut, h0, h1);
          p12_decode4_h2(vg.w, cg.y >> 16, lut, h2, h3);
          acc_g = dot8_h2_u4(h0, h1, h2, h3, xv1, acc_g);
          p12_decode4_h2(vu.z, cu.y & 0xFFFFu, lut, h0, h1);
          p12_decode4_h2(vu.w, cu.y >> 16, lut, h2, h3);
          acc_u = dot8_h2_u4(h0, h1, h2, h3, xv1, acc_u);
        } else {
          float w0, w1, w2, w3, w4, w5, w6, w7;
          p12_decode4_f32(vg.x, cg.x & 0xFFFFu, lut, w0, w1, w2, w3);
          p12_decode4_f32(vg.y, cg.x >> 16, lut, w4, w5, w6, w7);
          acc_g = dot8_bf16_u4(w0, w1, w2, w3, w4, w5, w6, w7, xv0, acc_g);
          p12_decode4_f32(vu.x, cu.x & 0xFFFFu, lut, w0, w1, w2, w3);
          p12_decode4_f32(vu.y, cu.x >> 16, lut, w4, w5, w6, w7);
          acc_u = dot8_bf16_u4(w0, w1, w2, w3, w4, w5, w6, w7, xv0, acc_u);

          p12_decode4_f32(vg.z, cg.y & 0xFFFFu, lut, w0, w1, w2, w3);
          p12_decode4_f32(vg.w, cg.y >> 16, lut, w4, w5, w6, w7);
          acc_g = dot8_bf16_u4(w0, w1, w2, w3, w4, w5, w6, w7, xv1, acc_g);
          p12_decode4_f32(vu.z, cu.y & 0xFFFFu, lut, w0, w1, w2, w3);
          p12_decode4_f32(vu.w, cu.y >> 16, lut, w4, w5, w6, w7);
          acc_u = dot8_bf16_u4(w0, w1, w2, w3, w4, w5, w6, w7, xv1, acc_u);
        }
      }
      if (rowptr != nullptr) {
        const int esg = __ldg(rowptr + r_g), eeg = __ldg(rowptr + r_g + 1);
        for (int i = esg + lane; i < eeg; i += LANES) {
          acc_g = fmaf(__ldg(eval + i), load_io1_f32<IS_BF16>(xm + __ldg(ecol + i)), acc_g);
        }
        const int esu = __ldg(rowptr + r_u), eeu = __ldg(rowptr + r_u + 1);
        for (int i = esu + lane; i < eeu; i += LANES) {
          acc_u = fmaf(__ldg(eval + i), load_io1_f32<IS_BF16>(xm + __ldg(ecol + i)), acc_u);
        }
      }
#pragma unroll
      for (int o = LANES >> 1; o > 0; o >>= 1) {
        acc_g += __shfl_down_sync(0xffffffffu, acc_g, o, LANES);
        acc_u += __shfl_down_sync(0xffffffffu, acc_u, o, LANES);
      }
      if (lane == 0) {
        store_io1<IS_BF16>(mid + (size_t)pr0 * N + r, apply_moe_act(acc_g, act_type) * acc_u);
      }
    } else {
      if (tid < 4) {
        const int pr_t = (tid < ng) ? p12_ld_ca_i32(gpairs + g + tid) : 0;
        s_pr[tid] = pr_t;
        s_tok[tid] = pr_t / top_k;
      }
      __syncthreads();
      if (valid_r) {
        float ag_acc[4] = {0.f, 0.f, 0.f, 0.f};
        float au_acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int q = lane; q < n16; q += LANES) {
          const uint4 vg = p12_ld_stream_u4(ag + q);
          const uint2 cg = p12_ld_stream_u2(eg + q);
          const uint4 vu = p12_ld_stream_u4(au + q);
          const uint2 cu = p12_ld_stream_u2(eu + q);
          if (last_tile && q + LANES >= n16) p12_pdl_trigger();
          if constexpr (!IS_BF16) {
            __half2 wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
            p12_decode4_h2(vg.x, cg.x & 0xFFFFu, lut, wg0, wg1);
            p12_decode4_h2(vg.y, cg.x >> 16, lut, wg2, wg3);
            p12_decode4_h2(vu.x, cu.x & 0xFFFFu, lut, wu0, wu1);
            p12_decode4_h2(vu.y, cu.x >> 16, lut, wu2, wu3);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              if (p < ng) {
                const uint4 xv = p12_ld_ca_u4(x8_base + (size_t)s_tok[p] * h8 + (q << 1));
                ag_acc[p] = dot8_h2_u4(wg0, wg1, wg2, wg3, xv, ag_acc[p]);
                au_acc[p] = dot8_h2_u4(wu0, wu1, wu2, wu3, xv, au_acc[p]);
              }
            }
            p12_decode4_h2(vg.z, cg.y & 0xFFFFu, lut, wg0, wg1);
            p12_decode4_h2(vg.w, cg.y >> 16, lut, wg2, wg3);
            p12_decode4_h2(vu.z, cu.y & 0xFFFFu, lut, wu0, wu1);
            p12_decode4_h2(vu.w, cu.y >> 16, lut, wu2, wu3);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              if (p < ng) {
                const uint4 xv = p12_ld_ca_u4(x8_base + (size_t)s_tok[p] * h8 + (q << 1) + 1);
                ag_acc[p] = dot8_h2_u4(wg0, wg1, wg2, wg3, xv, ag_acc[p]);
                au_acc[p] = dot8_h2_u4(wu0, wu1, wu2, wu3, xv, au_acc[p]);
              }
            }
          } else {
            const uint32_t vgs[4] = {vg.x, vg.y, vg.z, vg.w};
            const uint32_t cgs[4] = {cg.x & 0xFFFFu, cg.x >> 16, cg.y & 0xFFFFu, cg.y >> 16};
            const uint32_t vus[4] = {vu.x, vu.y, vu.z, vu.w};
            const uint32_t cus[4] = {cu.x & 0xFFFFu, cu.x >> 16, cu.y & 0xFFFFu, cu.y >> 16};
            const int h4 = H >> 2;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              float wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
              p12_decode4_f32(vgs[j], cgs[j], lut, wg0, wg1, wg2, wg3);
              p12_decode4_f32(vus[j], cus[j], lut, wu0, wu1, wu2, wu3);
              const int col4 = (q << 2) + j;
#pragma unroll
              for (int p = 0; p < 4; ++p) {
                if (p < ng) {
                  const uint2 xv = p12_ld_ca_u2(reinterpret_cast<const uint2*>(x) + (size_t)s_tok[p] * h4 + col4);
                  const float f0 = bf16_to_f32((uint16_t)(xv.x & 0xFFFFu));
                  const float f1 = bf16_to_f32((uint16_t)(xv.x >> 16));
                  const float f2 = bf16_to_f32((uint16_t)(xv.y & 0xFFFFu));
                  const float f3 = bf16_to_f32((uint16_t)(xv.y >> 16));
                  float g_p = ag_acc[p];
                  g_p = fmaf(wg0, f0, g_p); g_p = fmaf(wg1, f1, g_p); g_p = fmaf(wg2, f2, g_p); g_p = fmaf(wg3, f3, g_p);
                  ag_acc[p] = g_p;
                  float u_p = au_acc[p];
                  u_p = fmaf(wu0, f0, u_p); u_p = fmaf(wu1, f1, u_p); u_p = fmaf(wu2, f2, u_p); u_p = fmaf(wu3, f3, u_p);
                  au_acc[p] = u_p;
                }
              }
            }
          }
        }
        if (rowptr != nullptr) {
          const int esg = __ldg(rowptr + r_g), eeg = __ldg(rowptr + r_g + 1);
          for (int i = esg + lane; i < eeg; i += LANES) {
            const int col = __ldg(ecol + i);
            const float ev = __ldg(eval + i);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              if (p < ng) ag_acc[p] = fmaf(ev, load_io1_f32<IS_BF16>(x + (size_t)s_tok[p] * H + col), ag_acc[p]);
            }
          }
          const int esu = __ldg(rowptr + r_u), eeu = __ldg(rowptr + r_u + 1);
          for (int i = esu + lane; i < eeu; i += LANES) {
            const int col = __ldg(ecol + i);
            const float ev = __ldg(eval + i);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              if (p < ng) au_acc[p] = fmaf(ev, load_io1_f32<IS_BF16>(x + (size_t)s_tok[p] * H + col), au_acc[p]);
            }
          }
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          if (p < ng) {
            float gval = ag_acc[p];
            float uval = au_acc[p];
#pragma unroll
            for (int o = LANES >> 1; o > 0; o >>= 1) {
              gval += __shfl_down_sync(0xffffffffu, gval, o, LANES);
              uval += __shfl_down_sync(0xffffffffu, uval, o, LANES);
            }
            if (lane == 0) {
              store_io1<IS_BF16>(mid + (size_t)s_pr[p] * N + r, apply_moe_act(gval, act_type) * uval);
            }
          }
        }
      }
      if (!last_tile) __syncthreads();
    }
  }
  p12_pdl_trigger();
}

// Reads each active expert's w2 strictly ONCE per G_TILE=4 pair tile -> float pair_out[pr, H].
// Zero spills across sm_70..sm_120, zero shared memory; bit-identical to ungrouped w2_reduce_t.
template <bool IS_BF16, int LANES>
__global__ void __launch_bounds__(128, 6) k_p12_moe_w2_grouped_t(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const uint8_t* __restrict__ exp_luts,
    const uint16_t* __restrict__ mid,
    const int* __restrict__ gcount,
    const int* __restrict__ gexp,
    const int* __restrict__ goff,
    const int* __restrict__ gpairs,
    const float* __restrict__ topk_weights,
    float* __restrict__ out_f32,
    int H,
    int N,
    int top_k) {
  p12_pdl_wait();
  const int ue = blockIdx.y;
  if (ue >= p12_ld_ca_i32(gcount)) {
    p12_pdl_trigger();
    return;
  }

  constexpr int ROWS_PER_CTA = 128 / LANES;
  const int tid = threadIdx.x;
  const int sub = tid / LANES;
  const int lane = tid & (LANES - 1);
  const int r = blockIdx.x * ROWS_PER_CTA + sub;
  if (r >= H) {
    p12_pdl_trigger();
    return;
  }

  const int e = p12_ld_ca_i32(gexp + ue);
  const int pb = p12_ld_ca_i32(goff + ue);
  const int pe = p12_ld_ca_i32(goff + ue + 1);
  const P12Lut4 lut = p12_load_expert_lut4(exp_luts, e);

  const int row_idx = e * H + r;
  const int n16 = N >> 4;
  const int n8 = N >> 3;
  const uint4* a16 = reinterpret_cast<const uint4*>(sm + (size_t)row_idx * N);
  const uint2* e16 = reinterpret_cast<const uint2*>(ex + (size_t)row_idx * (N >> 1));
  const uint4* m8_base = reinterpret_cast<const uint4*>(mid);

  for (int g = pb; g < pe; g += 4) {
    const int ng = (pe - g < 4) ? (pe - g) : 4;
    const bool last_tile = (g + 4 >= pe);

    if (ng == 1) {
      const int pr0 = p12_ld_ca_i32(gpairs + g);
      const uint16_t* mk = mid + (size_t)pr0 * N;
      const uint4* m8 = reinterpret_cast<const uint4*>(mk);
      float acc = 0.f;
      for (int q = lane; q < n16; q += LANES) {
        const uint4 v4 = p12_ld_stream_u4(a16 + q);
        const uint2 c2 = p12_ld_stream_u2(e16 + q);
        if (last_tile && q + LANES >= n16) p12_pdl_trigger();
        const uint4 xv0 = p12_ld_ca_u4(m8 + (q << 1));
        const uint4 xv1 = p12_ld_ca_u4(m8 + (q << 1) + 1);
        if constexpr (!IS_BF16) {
          __half2 h0, h1, h2, h3;
          p12_decode4_h2(v4.x, c2.x & 0xFFFFu, lut, h0, h1);
          p12_decode4_h2(v4.y, c2.x >> 16, lut, h2, h3);
          acc = dot8_h2_u4(h0, h1, h2, h3, xv0, acc);
          p12_decode4_h2(v4.z, c2.y & 0xFFFFu, lut, h0, h1);
          p12_decode4_h2(v4.w, c2.y >> 16, lut, h2, h3);
          acc = dot8_h2_u4(h0, h1, h2, h3, xv1, acc);
        } else {
          float w0, w1, w2, w3, w4, w5, w6, w7;
          p12_decode4_f32(v4.x, c2.x & 0xFFFFu, lut, w0, w1, w2, w3);
          p12_decode4_f32(v4.y, c2.x >> 16, lut, w4, w5, w6, w7);
          acc = dot8_bf16_u4(w0, w1, w2, w3, w4, w5, w6, w7, xv0, acc);
          p12_decode4_f32(v4.z, c2.y & 0xFFFFu, lut, w0, w1, w2, w3);
          p12_decode4_f32(v4.w, c2.y >> 16, lut, w4, w5, w6, w7);
          acc = dot8_bf16_u4(w0, w1, w2, w3, w4, w5, w6, w7, xv1, acc);
        }
      }
      if (rowptr != nullptr) {
        const int es = __ldg(rowptr + row_idx), ee = __ldg(rowptr + row_idx + 1);
        for (int i = es + lane; i < ee; i += LANES) {
          acc = fmaf(__ldg(eval + i), load_io1_f32<IS_BF16>(mk + __ldg(ecol + i)), acc);
        }
      }
#pragma unroll
      for (int o = LANES >> 1; o > 0; o >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, o, LANES);
      }
      if (lane == 0) {
        const float wt = p12_ld_ca_f32(topk_weights + pr0);
        atomicAdd(out_f32 + (size_t)(pr0 / top_k) * H + r, acc * wt);
      }
    } else {
      int pr[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        pr[p] = (p < ng) ? p12_ld_ca_i32(gpairs + g + p) : 0;
      }
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      for (int q = lane; q < n16; q += LANES) {
        const uint4 v4 = p12_ld_stream_u4(a16 + q);
        const uint2 c2 = p12_ld_stream_u2(e16 + q);
        if (last_tile && q + LANES >= n16) p12_pdl_trigger();
        if constexpr (!IS_BF16) {
          __half2 h0, h1, h2, h3;
          p12_decode4_h2(v4.x, c2.x & 0xFFFFu, lut, h0, h1);
          p12_decode4_h2(v4.y, c2.x >> 16, lut, h2, h3);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            if (p < ng) {
              const uint4 xv = p12_ld_ca_u4(m8_base + (size_t)pr[p] * n8 + (q << 1));
              acc[p] = dot8_h2_u4(h0, h1, h2, h3, xv, acc[p]);
            }
          }
          p12_decode4_h2(v4.z, c2.y & 0xFFFFu, lut, h0, h1);
          p12_decode4_h2(v4.w, c2.y >> 16, lut, h2, h3);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            if (p < ng) {
              const uint4 xv = p12_ld_ca_u4(m8_base + (size_t)pr[p] * n8 + (q << 1) + 1);
              acc[p] = dot8_h2_u4(h0, h1, h2, h3, xv, acc[p]);
            }
          }
        } else {
          const uint32_t vs[4] = {v4.x, v4.y, v4.z, v4.w};
          const uint32_t cs[4] = {c2.x & 0xFFFFu, c2.x >> 16, c2.y & 0xFFFFu, c2.y >> 16};
          const int n4 = N >> 2;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float w0, w1, w2, w3;
            p12_decode4_f32(vs[j], cs[j], lut, w0, w1, w2, w3);
            const int col4 = (q << 2) + j;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              if (p < ng) {
                const uint2 xv = p12_ld_ca_u2(reinterpret_cast<const uint2*>(mid) + (size_t)pr[p] * n4 + col4);
                float a = acc[p];
                a = fmaf(w0, bf16_to_f32((uint16_t)(xv.x & 0xFFFFu)), a);
                a = fmaf(w1, bf16_to_f32((uint16_t)(xv.x >> 16)), a);
                a = fmaf(w2, bf16_to_f32((uint16_t)(xv.y & 0xFFFFu)), a);
                a = fmaf(w3, bf16_to_f32((uint16_t)(xv.y >> 16)), a);
                acc[p] = a;
              }
            }
          }
        }
      }
      if (rowptr != nullptr) {
        const int es = __ldg(rowptr + row_idx), ee = __ldg(rowptr + row_idx + 1);
        for (int i = es + lane; i < ee; i += LANES) {
          const int col = __ldg(ecol + i);
          const float ev = __ldg(eval + i);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            if (p < ng) acc[p] = fmaf(ev, load_io1_f32<IS_BF16>(mid + (size_t)pr[p] * N + col), acc[p]);
          }
        }
      }
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        if (p < ng) {
          float v = acc[p];
#pragma unroll
          for (int o = LANES >> 1; o > 0; o >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, o, LANES);
          }
          if (lane == 0) {
            const float wt = p12_ld_ca_f32(topk_weights + pr[p]);
            atomicAdd(out_f32 + (size_t)(pr[p] / top_k) * H + r, v * wt);
          }
        }
      }
    }
  }
  p12_pdl_trigger();
}

// Single-pass L2-hot FP32 -> FP16/BF16 conversion after grouped atomicAdd W2.
template <bool IS_BF16>
__global__ void __launch_bounds__(256, 4) k_p12_moe_f32_to_io_t(
    const float* __restrict__ out_f32,
    uint16_t* __restrict__ out,
    int total_elems) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total_elems) return;
  p12_pdl_wait();
  store_io1<IS_BF16>(out + idx, p12_ld_ca_f32(out_f32 + idx));
}

// Deterministic weighted reduction over top_k from L2-hot pair_out[M*top_k, H].
template <bool IS_BF16>
__global__ void __launch_bounds__(256, 4) k_p12_moe_pair_reduce_t(
    const float* __restrict__ pair_out,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    uint16_t* __restrict__ out,
    int E,
    int H,
    int top_k) {
  const int r = blockIdx.x * 256 + threadIdx.x;
  if (r >= H) return;
  const int m = blockIdx.y;
  p12_pdl_wait();
  float total = 0.f;
  const int base = m * top_k;
  for (int k = 0; k < top_k; ++k) {
    const int e = p12_ld_ca_i32(topk_ids + base + k);
    if ((unsigned)e >= (unsigned)E) continue;
    const float wt = p12_ld_ca_f32(topk_weights + base + k);
    const float pv = p12_ld_ca_f32(pair_out + (size_t)(base + k) * H + r);
    total = fmaf(wt, pv, total);
  }
  store_io1<IS_BF16>(out + (size_t)m * H + r, total);
}

// ============================================================================
// 3. Unpack / Escape Kernels (Prefill Path)
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_p12_unpack_expert_vec16(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_luts,
    __half* __restrict__ out,
    int expert_id,
    size_t n16) {
  size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= n16) return;
  const P12Lut4 lut = p12_load_expert_lut4(exp_luts, expert_id);
  const size_t base_q = (size_t)expert_id * n16 + q;
  uint4 v4 = p12_ld_stream_u4(((const uint4*)sm) + base_q);
  uint2 c2 = p12_ld_stream_u2(((const uint2*)ex) + base_q);
  __half2 h[8];
  p12_decode4_h2(v4.x, c2.x & 0xFFFFu, lut, h[0], h[1]);
  p12_decode4_h2(v4.y, c2.x >> 16, lut, h[2], h[3]);
  p12_decode4_h2(v4.z, c2.y & 0xFFFFu, lut, h[4], h[5]);
  p12_decode4_h2(v4.w, c2.y >> 16, lut, h[6], h[7]);
  uint4* o4 = (uint4*)out;
  o4[2 * q] = *reinterpret_cast<uint4*>(&h[0]);
  o4[2 * q + 1] = *reinterpret_cast<uint4*>(&h[4]);
  p12_pdl_trigger();
}

__global__ void __launch_bounds__(256, 4) k_p12_esc_expert_h16(
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    __half* __restrict__ out,
    int expert_id,
    int rows,
    int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int gr = expert_id * rows + r;
  int s0 = __ldg(rowptr + gr), s1 = __ldg(rowptr + gr + 1);
  if (s0 >= s1) return;
  p12_pdl_wait();
  for (int i = s0; i < s1; ++i) {
    out[(size_t)r * cols + __ldg(ecol + i)] = __float2half(__ldg(eval + i));
  }
}

__global__ void __launch_bounds__(256, 4) k_p12_unpack_range_vec16(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_luts,
    __half* __restrict__ out,
    int e_start,
    size_t n16) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n16) return;
  int e_off = blockIdx.y;
  int e = e_start + e_off;
  const P12Lut4 lut = p12_load_expert_lut4(exp_luts, e);
  const uint4* sm16 = (const uint4*)(sm + (size_t)e * (n16 << 4));
  const uint2* ex8 = (const uint2*)(ex + (size_t)e * (n16 << 3));
  uint4* out16 = (uint4*)(out + (size_t)e_off * (n16 << 4));
  uint4 sv = p12_ld_stream_u4(sm16 + i);
  uint2 ev = p12_ld_stream_u2(ex8 + i);
  __half2 h[8];
  p12_decode4_h2(sv.x, ev.x & 0xFFFFu, lut, h[0], h[1]);
  p12_decode4_h2(sv.y, ev.x >> 16, lut, h[2], h[3]);
  p12_decode4_h2(sv.z, ev.y & 0xFFFFu, lut, h[4], h[5]);
  p12_decode4_h2(sv.w, ev.y >> 16, lut, h[6], h[7]);
  out16[2 * i] = *reinterpret_cast<uint4*>(&h[0]);
  out16[2 * i + 1] = *reinterpret_cast<uint4*>(&h[4]);
  p12_pdl_trigger();
}

__global__ void __launch_bounds__(256, 4) k_p12_esc_range_h16(
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    __half* __restrict__ out,
    int e_start,
    int rows,
    int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int e_off = blockIdx.y;
  int gr = (e_start + e_off) * rows + r;
  int s0 = __ldg(rowptr + gr), s1 = __ldg(rowptr + gr + 1);
  if (s0 >= s1) return;
  p12_pdl_wait();
  __half* dst = out + (size_t)e_off * (size_t)rows * cols + (size_t)r * cols;
  for (int i = s0; i < s1; ++i) {
    dst[__ldg(ecol + i)] = __float2half(__ldg(eval + i));
  }
}

__global__ void __launch_bounds__(256, 4) k_p12_moe_unpack_bf16_u16(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_luts,
    uint16_t* __restrict__ out,
    size_t per_exp_elems) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= per_exp_elems) return;
  int e = blockIdx.y;
  const P12Lut4 lut = p12_load_expert_lut4(exp_luts, e);
  size_t g_idx = (size_t)e * per_exp_elems + i;
  uint8_t pb = ex[(size_t)e * (per_exp_elems >> 1) + (i >> 1)];
  uint32_t code = (i & 1u) ? ((pb >> 4) & 0xFu) : (pb & 0xFu);
  out[g_idx] = decode_p12_u16_scalar(sm[g_idx], code, lut);
  p12_pdl_trigger();
}

__global__ void __launch_bounds__(256, 4) k_p12_moe_esc_bf16_u16(
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    uint16_t* __restrict__ out,
    int rows,
    int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int e = blockIdx.y;
  int gr = e * rows + r;
  int s0 = __ldg(rowptr + gr), s1 = __ldg(rowptr + gr + 1);
  if (s0 >= s1) return;
  p12_pdl_wait();
  uint16_t* dst = out + ((size_t)e * rows + r) * cols;
  for (int i = s0; i < s1; ++i) {
    dst[__ldg(ecol + i)] = (uint16_t)(__float_as_uint(__ldg(eval + i)) >> 16);
  }
}

__global__ void __launch_bounds__(256, 4) k_p12_unpack_range_bf16_vec16(
    const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_luts, uint16_t* __restrict__ out,
    int e_start, size_t n16) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n16) return;
  int e_off = blockIdx.y;
  int e = e_start + e_off;
  const P12Lut4 lut = p12_load_expert_lut4(exp_luts, e);
  const uint4* sm16 = (const uint4*)(sm + (size_t)e * (n16 << 4));
  const uint2* ex8 = (const uint2*)(ex + (size_t)e * (n16 << 3));
  uint4* out16 = (uint4*)(out + (size_t)e_off * (n16 << 4));
  uint4 sv = p12_ld_stream_u4(sm16 + i);
  uint2 ev = p12_ld_stream_u2(ex8 + i);
  uint32_t o0, o1, o2, o3, o4, o5, o6, o7;
  p12_decode4_bf16x2(sv.x, ev.x & 0xFFFFu, lut, o0, o1);
  p12_decode4_bf16x2(sv.y, ev.x >> 16, lut, o2, o3);
  p12_decode4_bf16x2(sv.z, ev.y & 0xFFFFu, lut, o4, o5);
  p12_decode4_bf16x2(sv.w, ev.y >> 16, lut, o6, o7);
  out16[2 * i] = make_uint4(o0, o1, o2, o3);
  out16[2 * i + 1] = make_uint4(o4, o5, o6, o7);
  p12_pdl_trigger();
}

__global__ void __launch_bounds__(256, 4) k_p12_esc_range_bf16(
    const int* __restrict__ rowptr, const int* __restrict__ ecol,
    const float* __restrict__ eval, uint16_t* __restrict__ out,
    int e_start, int rows, int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int e_off = blockIdx.y;
  int gr = (e_start + e_off) * rows + r;
  int s0 = __ldg(rowptr + gr), s1 = __ldg(rowptr + gr + 1);
  if (s0 >= s1) return;
  p12_pdl_wait();
  uint16_t* dst = out + (size_t)e_off * (size_t)rows * cols + (size_t)r * cols;
  for (int i = s0; i < s1; ++i) {
    dst[__ldg(ecol + i)] = (uint16_t)(__float_as_uint(__ldg(eval + i)) >> 16);
  }
}

// Sorted-bucket fused prefill helpers (SM70 FP16)
__global__ void __launch_bounds__(256, 4) k_p12_unpack_list_vec16(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_luts,
    const int* __restrict__ exp_ids,
    __half* __restrict__ out,
    size_t n16) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n16) return;
  int e_off = blockIdx.y;
  int e = exp_ids[e_off];
  const P12Lut4 lut = p12_load_expert_lut4(exp_luts, e);
  const uint4* sm16 = (const uint4*)(sm + (size_t)e * (n16 << 4));
  const uint2* ex8 = (const uint2*)(ex + (size_t)e * (n16 << 3));
  uint4* out16 = (uint4*)(out + (size_t)e_off * (n16 << 4));
  uint4 sv = p12_ld_stream_u4(sm16 + i);
  uint2 ev = p12_ld_stream_u2(ex8 + i);
  __half2 h[8];
  p12_decode4_h2(sv.x, ev.x & 0xFFFFu, lut, h[0], h[1]);
  p12_decode4_h2(sv.y, ev.x >> 16, lut, h[2], h[3]);
  p12_decode4_h2(sv.z, ev.y & 0xFFFFu, lut, h[4], h[5]);
  p12_decode4_h2(sv.w, ev.y >> 16, lut, h[6], h[7]);
  out16[2 * i] = *reinterpret_cast<uint4*>(&h[0]);
  out16[2 * i + 1] = *reinterpret_cast<uint4*>(&h[4]);
}

__global__ void __launch_bounds__(256, 4) k_p12_esc_list_h16(
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const int* __restrict__ exp_ids,
    __half* __restrict__ out,
    int rows,
    int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int e_off = blockIdx.y;
  int e = exp_ids[e_off];
  int gr = e * rows + r;
  __half* dst = out + (size_t)e_off * (size_t)rows * cols + (size_t)r * cols;
  for (int i = rowptr[gr]; i < rowptr[gr + 1]; ++i) {
    dst[ecol[i]] = __float2half(eval[i]);
  }
}

__global__ void __launch_bounds__(128, 4) k_moe_pad_x_h16(
    const __half* __restrict__ x_sorted,
    const int* __restrict__ exp_starts,
    const int* __restrict__ exp_counts,
    __half* __restrict__ x_pad,
    int ec, int max_c, int H) {
  int e_off = blockIdx.z;
  int p = blockIdx.y;
  int h8 = blockIdx.x * blockDim.x + threadIdx.x;
  int H8 = H >> 3;
  if (h8 >= H8) return;
  int cnt = exp_counts[e_off];
  uint4* dst = (uint4*)(x_pad + ((size_t)e_off * max_c + p) * H);
  if (p < cnt) {
    int src_row = exp_starts[e_off] + p;
    const uint4* src = (const uint4*)(x_sorted + (size_t)src_row * H);
    dst[h8] = src[h8];
  } else {
    dst[h8] = make_uint4(0, 0, 0, 0);
  }
}

__global__ void __launch_bounds__(128, 4) k_moe_act_pad_h16(
    const __half* __restrict__ gu,
    __half* __restrict__ act,
    const int* __restrict__ exp_counts,
    int ec, int max_c, int N, int act_type) {
  int e_off = blockIdx.z;
  int p = blockIdx.y;
  if (p >= exp_counts[e_off]) return;
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= N) return;
  const __half* row = gu + ((size_t)e_off * max_c + p) * (2 * N);
  __half* dst = act + ((size_t)e_off * max_c + p) * N;
  float g = __half2float(row[c]);
  float u = __half2float(row[c + N]);
  float s;
  if (act_type == 0) {
    float c0 = 0.7978845608f * (g + 0.044715f * g * g * g);
    s = 0.5f * g * (1.0f + tanhf(c0));
  } else {
    s = g / (1.0f + __expf(-g));
  }
  dst[c] = __float2half(s * u);
}

__global__ void __launch_bounds__(128, 4) k_moe_unpad_y_h16(
    const __half* __restrict__ y_pad,
    const int* __restrict__ exp_starts,
    const int* __restrict__ exp_counts,
    __half* __restrict__ y_sorted,
    int ec, int max_c, int H) {
  int e_off = blockIdx.z;
  int p = blockIdx.y;
  if (p >= exp_counts[e_off]) return;
  int h8 = blockIdx.x * blockDim.x + threadIdx.x;
  int H8 = H >> 3;
  if (h8 >= H8) return;
  int dst_row = exp_starts[e_off] + p;
  const uint4* src = (const uint4*)(y_pad + ((size_t)e_off * max_c + p) * H);
  uint4* dst = (uint4*)(y_sorted + (size_t)dst_row * H);
  dst[h8] = src[h8];
}

__global__ void __launch_bounds__(256, 4) k_invert_perm_i32(const int* __restrict__ order, int* __restrict__ inv, int T) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < T) inv[order[i]] = i;
}

__global__ void __launch_bounds__(256, 4) k_moe_gather_reduce_h16(
    const __half* __restrict__ y_sorted,
    const int* __restrict__ inv_order,
    const float* __restrict__ topk_weights,
    __half* __restrict__ out,
    int M, int H, int top_k) {
  int m = blockIdx.y;
  int h2 = blockIdx.x * blockDim.x + threadIdx.x;
  int H2 = H >> 1;
  if (h2 >= H2) return;
  float acc0 = 0.0f, acc1 = 0.0f;
  const int* io = inv_order + (size_t)m * top_k;
  const float* wt = topk_weights + (size_t)m * top_k;
  const __half2* y2 = (const __half2*)y_sorted;
  for (int k = 0; k < top_k; ++k) {
    int pos = io[k];
    float w = wt[k];
    __half2 v = y2[(size_t)pos * H2 + h2];
    acc0 += __low2float(v) * w;
    acc1 += __high2float(v) * w;
  }
  ((__half2*)out)[(size_t)m * H2 + h2] = __floats2half2_rn(acc0, acc1);
}



// ============================================================================
// 4. Fused SMEM-PRMT + FP16 WMMA (HMMA.884 16x16x16) MoE Prefill Kernels
//    Eliminates unpack-to-VRAM, x_pad, gu buffer, and y_unpad round-trips.
//    Tile geometry: MT=128, BK=64 (supports K % 16 == 0), 256 threads (8 warps),
//    27 KiB shared memory (union of tile & per-warp epilogue), exact FP32 CSR escapes.
//    - MT=128 avoids splitting typical 64..100-token expert slices (zero 2x weight reads).
//    - BK=64 gives 4 consecutive threads per weight row: 64B sm + 32B ex = 100% HBM sector
//      utilization and 128B full cache-line activation loads.
// ============================================================================
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)

template <bool MULTI_WINDOW>
__global__ void __launch_bounds__(256, 3) k_p12_moe_w13_act_wmma_h16(
    const uint8_t* __restrict__ w13_sm,
    const uint8_t* __restrict__ w13_ex,
    const int* __restrict__ w13_rowptr,
    const int* __restrict__ w13_ecol,
    const float* __restrict__ w13_eval,
    const uint8_t* __restrict__ w13_luts,
    const __half* __restrict__ x_sorted,
    const int* __restrict__ tile_e,
    const int* __restrict__ tile_st,
    const int* __restrict__ tile_cnt,
    __half* __restrict__ act_sorted,
    int N,
    int H,
    int act_type) {
  using namespace nvcuda;
  constexpr int LD = 72;  // 64 + 8 halves = 144 B (16B aligned, bank-conflict free)
  __shared__ union {
    struct {
      __half x[128][LD];   // 18,432 B
      __half wg[32][LD];   //  4,608 B
      __half wu[32][LD];   //  4,608 B
    } tile;                // 27,648 B
    struct {
      float g[8][16][16];  //  8,192 B
      float u[8][16][16];  //  8,192 B
    } ep;                  // 16,384 B
  } smem;

  const int n_base = (int)blockIdx.x * 32;
  const int tile_idx = (int)blockIdx.y;
  const int cnt = __ldg(tile_cnt + tile_idx);
  if (cnt <= 0) return;
  const int e = __ldg(tile_e + tile_idx);
  const int st = __ldg(tile_st + tile_idx);

  const int tid = (int)threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  // 4 warps in M (32 rows each = 128 total) x 2 warps in N (16 gate + 16 up each = 32 total)
  const int warp_m = wid >> 1;
  const int warp_n = wid & 1;
  const int m_off = warp_m * 32;
  const int n_off = warp_n * 16;

  const P12Lut4 lut_raw = p12_load_expert_lut4(w13_luts, e);

  // Per-thread X tile load coordinates: 8 threads/row (128B full cache line), 32 rows/step x 4 steps.
  const int xm_row0 = tid >> 3;         // 0..31
  const int xm_k = (tid & 7) << 3;      // 0, 8, 16, 24, 32, 40, 48, 56

  // Per-thread W13 tile load coordinates: 128 threads for 32 gate rows, 128 threads for 32 up rows.
  // 4 consecutive threads per row -> 64B sm + 32B ex (100% HBM sector utilization).
  const int is_up = tid >> 7;
  const int wtid = tid & 127;
  const int w_r = wtid >> 2;            // 0..31
  const int w_k = (wtid & 3) << 4;      // 0, 16, 32, 48
  const int w_n = n_base + w_r;
  const bool w_valid = (w_n < N);
  const int w_gr = e * (2 * N) + (is_up ? N : 0) + w_n;
  const uint8_t* w_sm_ptr = w13_sm + (size_t)w_gr * H + w_k;
  const uint8_t* w_ex_ptr = w13_ex + (size_t)w_gr * (H >> 1) + (w_k >> 1);
  __half* s_w_dst = is_up ? &smem.tile.wu[w_r][w_k] : &smem.tile.wg[w_r][w_k];

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_g[2];
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_u[2];
  wmma::fill_fragment(acc_g[0], 0.0f);
  wmma::fill_fragment(acc_g[1], 0.0f);
  wmma::fill_fragment(acc_u[0], 0.0f);
  wmma::fill_fragment(acc_u[1], 0.0f);

  const bool do_m0 = (m_off < cnt);
  const bool do_m1 = (m_off + 16 < cnt);

  if constexpr (!MULTI_WINDOW) {
    const int lut_shift = p12_compute_lut_h16_shift(lut_raw);
    const P12Lut4 lut = p12_shift_lut4(lut_raw, lut_shift);
    const float inv_scale = (lut_shift == 0) ? 1.0f : p12_pow2_f32(-lut_shift);

    for (int k = 0; k < H; k += 64) {
      const int k_rem = H - k;
      const bool xk_ok = (xm_k < k_rem);
      #pragma unroll
      for (int step = 0; step < 4; ++step) {
        const int mr = xm_row0 + (step << 5);
        if (mr < cnt && xk_ok) {
          *reinterpret_cast<uint4*>(&smem.tile.x[mr][xm_k]) =
              __ldg(reinterpret_cast<const uint4*>(x_sorted + (size_t)(st + mr) * H + k + xm_k));
        } else {
          *reinterpret_cast<uint4*>(&smem.tile.x[mr][xm_k]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }

      if (w_valid && (w_k < k_rem)) {
        const uint4 sv = p12_ld_stream_u4(reinterpret_cast<const uint4*>(w_sm_ptr + k));
        const uint2 ev = p12_ld_stream_u2(reinterpret_cast<const uint2*>(w_ex_ptr + (k >> 1)));
        __half2 h[8];
        p12_decode4_h2(sv.x, ev.x & 0xFFFFu, lut, h[0], h[1]);
        p12_decode4_h2(sv.y, ev.x >> 16, lut, h[2], h[3]);
        p12_decode4_h2(sv.z, ev.y & 0xFFFFu, lut, h[4], h[5]);
        p12_decode4_h2(sv.w, ev.y >> 16, lut, h[6], h[7]);
        *reinterpret_cast<uint4*>(s_w_dst) = *reinterpret_cast<uint4*>(&h[0]);
        *reinterpret_cast<uint4*>(s_w_dst + 8) = *reinterpret_cast<uint4*>(&h[4]);
      } else {
        *reinterpret_cast<uint4*>(s_w_dst) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(s_w_dst + 8) = make_uint4(0u, 0u, 0u, 0u);
      }

      __syncthreads();

      if (do_m0) {
        const int k_steps = (k_rem >= 64) ? 4 : (k_rem >> 4);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          if (ks < k_steps) {
            const int ko = ks << 4;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, &smem.tile.wg[n_off][ko], LD);
            wmma::load_matrix_sync(fa, &smem.tile.x[m_off][ko], LD);
            wmma::mma_sync(acc_g[0], fa, fb, acc_g[0]);
            if (do_m1) {
              wmma::load_matrix_sync(fa, &smem.tile.x[m_off + 16][ko], LD);
              wmma::mma_sync(acc_g[1], fa, fb, acc_g[1]);
            }
            wmma::load_matrix_sync(fb, &smem.tile.wu[n_off][ko], LD);
            wmma::load_matrix_sync(fa, &smem.tile.x[m_off][ko], LD);
            wmma::mma_sync(acc_u[0], fa, fb, acc_u[0]);
            if (do_m1) {
              wmma::load_matrix_sync(fa, &smem.tile.x[m_off + 16][ko], LD);
              wmma::mma_sync(acc_u[1], fa, fb, acc_u[1]);
            }
          }
        }
      }

      __syncthreads();
    }

    if (do_m0 && inv_scale != 1.0f) {
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ti = 0; ti < acc_g[mi].num_elements; ++ti) {
          acc_g[mi].x[ti] *= inv_scale;
          acc_u[mi].x[ti] *= inv_scale;
        }
      }
    }
  } else {
    int prev_max_e = 0;
    P12Lut4 lut;
    int lut_shift = 0;
    while (p12_next_lut_window(lut_raw, prev_max_e, lut, lut_shift, prev_max_e)) {
      const float inv_scale = (lut_shift == 0) ? 1.0f : p12_pow2_f32(-lut_shift);
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> wg_cur[2];
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> wu_cur[2];
      wmma::fill_fragment(wg_cur[0], 0.0f);
      wmma::fill_fragment(wg_cur[1], 0.0f);
      wmma::fill_fragment(wu_cur[0], 0.0f);
      wmma::fill_fragment(wu_cur[1], 0.0f);

      for (int k = 0; k < H; k += 64) {
        const int k_rem = H - k;
        const bool xk_ok = (xm_k < k_rem);
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
          const int mr = xm_row0 + (step << 5);
          if (mr < cnt && xk_ok) {
            *reinterpret_cast<uint4*>(&smem.tile.x[mr][xm_k]) =
                __ldg(reinterpret_cast<const uint4*>(x_sorted + (size_t)(st + mr) * H + k + xm_k));
          } else {
            *reinterpret_cast<uint4*>(&smem.tile.x[mr][xm_k]) = make_uint4(0u, 0u, 0u, 0u);
          }
        }

        if (w_valid && (w_k < k_rem)) {
          const uint4 sv = p12_ld_stream_u4(reinterpret_cast<const uint4*>(w_sm_ptr + k));
          const uint2 ev = p12_ld_stream_u2(reinterpret_cast<const uint2*>(w_ex_ptr + (k >> 1)));
          __half2 h[8];
          p12_decode4_h2(sv.x, ev.x & 0xFFFFu, lut, h[0], h[1]);
          p12_decode4_h2(sv.y, ev.x >> 16, lut, h[2], h[3]);
          p12_decode4_h2(sv.z, ev.y & 0xFFFFu, lut, h[4], h[5]);
          p12_decode4_h2(sv.w, ev.y >> 16, lut, h[6], h[7]);
          *reinterpret_cast<uint4*>(s_w_dst) = *reinterpret_cast<uint4*>(&h[0]);
          *reinterpret_cast<uint4*>(s_w_dst + 8) = *reinterpret_cast<uint4*>(&h[4]);
        } else {
          *reinterpret_cast<uint4*>(s_w_dst) = make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(s_w_dst + 8) = make_uint4(0u, 0u, 0u, 0u);
        }

        __syncthreads();

        if (do_m0) {
          const int k_steps = (k_rem >= 64) ? 4 : (k_rem >> 4);
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            if (ks < k_steps) {
              const int ko = ks << 4;
              wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
              wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
              wmma::load_matrix_sync(fb, &smem.tile.wg[n_off][ko], LD);
              wmma::load_matrix_sync(fa, &smem.tile.x[m_off][ko], LD);
              wmma::mma_sync(wg_cur[0], fa, fb, wg_cur[0]);
              if (do_m1) {
                wmma::load_matrix_sync(fa, &smem.tile.x[m_off + 16][ko], LD);
                wmma::mma_sync(wg_cur[1], fa, fb, wg_cur[1]);
              }
              wmma::load_matrix_sync(fb, &smem.tile.wu[n_off][ko], LD);
              wmma::load_matrix_sync(fa, &smem.tile.x[m_off][ko], LD);
              wmma::mma_sync(wu_cur[0], fa, fb, wu_cur[0]);
              if (do_m1) {
                wmma::load_matrix_sync(fa, &smem.tile.x[m_off + 16][ko], LD);
                wmma::mma_sync(wu_cur[1], fa, fb, wu_cur[1]);
              }
            }
          }
        }

        __syncthreads();
      }

      if (do_m0) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          #pragma unroll
          for (int ti = 0; ti < acc_g[mi].num_elements; ++ti) {
            acc_g[mi].x[ti] = fmaf(wg_cur[mi].x[ti], inv_scale, acc_g[mi].x[ti]);
            acc_u[mi].x[ti] = fmaf(wu_cur[mi].x[ti], inv_scale, acc_u[mi].x[ti]);
          }
        }
      }
    }
  }

  if (!do_m0) return;

  // Check CSR escapes once for 16 gate rows (lanes 0..15) and 16 up rows (lanes 16..31).
  int es = 0, ee = 0;
  const int rn_lane = lane & 15;
  const int n_lane = n_base + n_off + rn_lane;
  if (w13_rowptr != nullptr && n_lane < N) {
    const int gr = e * (2 * N) + ((lane >= 16) ? N : 0) + n_lane;
    es = __ldg(w13_rowptr + gr);
    ee = __ldg(w13_rowptr + gr + 1);
  }
  const bool warp_has_esc = (__any_sync(0xFFFFFFFFu, es < ee) != 0);

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int m_base = m_off + (mi << 4);
    if (m_base >= cnt) break;
    wmma::store_matrix_sync(&smem.ep.g[wid][0][0], acc_g[mi], 16, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.ep.u[wid][0][0], acc_u[mi], 16, wmma::mem_row_major);
    __syncwarp();

    if (warp_has_esc) {
      if (es < ee) {
        float (*ep_dst)[16] = (lane < 16) ? smem.ep.g[wid] : smem.ep.u[wid];
        for (int i = es; i < ee; ++i) {
          const int col = __ldg(w13_ecol + i);
          const float ev = __ldg(w13_eval + i);
          for (int lm = 0; lm < 16; ++lm) {
            if (m_base + lm < cnt) {
              const float xv = __half2float(__ldg(x_sorted + (size_t)(st + m_base + lm) * H + col));
              ep_dst[lm][rn_lane] = fmaf(ev, xv, ep_dst[lm][rn_lane]);
            }
          }
        }
      }
      __syncwarp();
    }

    if (n_lane < N) {
      #pragma unroll
      for (int lm = (lane >> 4); lm < 16; lm += 2) {
        const int m = m_base + lm;
        if (m < cnt) {
          const float g = smem.ep.g[wid][lm][rn_lane];
          const float u = smem.ep.u[wid][lm][rn_lane];
          act_sorted[(size_t)(st + m) * N + n_lane] = __float2half(apply_moe_act(g, act_type) * u);
        }
      }
    }
    __syncwarp();
  }
}

template <bool MULTI_WINDOW>
__global__ void __launch_bounds__(256, 3) k_p12_moe_w2_wmma_h16(
    const uint8_t* __restrict__ w2_sm,
    const uint8_t* __restrict__ w2_ex,
    const int* __restrict__ w2_rowptr,
    const int* __restrict__ w2_ecol,
    const float* __restrict__ w2_eval,
    const uint8_t* __restrict__ w2_luts,
    const __half* __restrict__ act_sorted,
    const int* __restrict__ tile_e,
    const int* __restrict__ tile_st,
    const int* __restrict__ tile_cnt,
    __half* __restrict__ y_sorted,
    int H,
    int N) {
  using namespace nvcuda;
  constexpr int LD = 72;  // 64 + 8 halves = 144 B (16B aligned, bank-conflict free)
  __shared__ union {
    struct {
      __half a[128][LD];  // 18,432 B
      __half w[64][LD];   //  9,216 B
    } tile;               // 27,648 B
    float ep[8][16][32];  // 16,384 B
  } smem;

  const int h_base = (int)blockIdx.x * 64;
  const int tile_idx = (int)blockIdx.y;
  const int cnt = __ldg(tile_cnt + tile_idx);
  if (cnt <= 0) return;
  const int e = __ldg(tile_e + tile_idx);
  const int st = __ldg(tile_st + tile_idx);

  const int tid = (int)threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  // 4 warps in M (32 rows each = 128 total) x 2 warps in H (32 cols each = 64 total)
  const int warp_m = wid >> 1;
  const int warp_h = wid & 1;
  const int m_off = warp_m * 32;
  const int h_off = warp_h * 32;

  const P12Lut4 lut_raw = p12_load_expert_lut4(w2_luts, e);

  // Per-thread A tile load coordinates: 8 threads/row, 32 rows/step x 4 steps.
  const int am_row0 = tid >> 3;         // 0..31
  const int am_k = (tid & 7) << 3;      // 0, 8, 16, 24, 32, 40, 48, 56

  // Per-thread W2 tile load coordinates: 256 threads = 64 rows x 4 chunks (16 weights each).
  // 4 consecutive threads per row -> 64B sm + 32B ex (100% HBM sector utilization).
  const int w_r = tid >> 2;             // 0..63
  const int w_k = (tid & 3) << 4;       // 0, 16, 32, 48
  const int w_h = h_base + w_r;
  const bool w_valid = (w_h < H);
  const int w_gr = e * H + w_h;
  const uint8_t* w_sm_ptr = w2_sm + (size_t)w_gr * N + w_k;
  const uint8_t* w_ex_ptr = w2_ex + (size_t)w_gr * (N >> 1) + (w_k >> 1);
  __half* s_w_dst = &smem.tile.w[w_r][w_k];

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
  wmma::fill_fragment(acc[0][0], 0.0f);
  wmma::fill_fragment(acc[0][1], 0.0f);
  wmma::fill_fragment(acc[1][0], 0.0f);
  wmma::fill_fragment(acc[1][1], 0.0f);

  const bool do_m0 = (m_off < cnt);
  const bool do_m1 = (m_off + 16 < cnt);

  if constexpr (!MULTI_WINDOW) {
    const int lut_shift = p12_compute_lut_h16_shift(lut_raw);
    const P12Lut4 lut = p12_shift_lut4(lut_raw, lut_shift);
    const float inv_scale = (lut_shift == 0) ? 1.0f : p12_pow2_f32(-lut_shift);

    for (int k = 0; k < N; k += 64) {
      const int k_rem = N - k;
      const bool ak_ok = (am_k < k_rem);
      #pragma unroll
      for (int step = 0; step < 4; ++step) {
        const int mr = am_row0 + (step << 5);
        if (mr < cnt && ak_ok) {
          *reinterpret_cast<uint4*>(&smem.tile.a[mr][am_k]) =
              __ldg(reinterpret_cast<const uint4*>(act_sorted + (size_t)(st + mr) * N + k + am_k));
        } else {
          *reinterpret_cast<uint4*>(&smem.tile.a[mr][am_k]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }

      if (w_valid && (w_k < k_rem)) {
        const uint4 sv = p12_ld_stream_u4(reinterpret_cast<const uint4*>(w_sm_ptr + k));
        const uint2 ev = p12_ld_stream_u2(reinterpret_cast<const uint2*>(w_ex_ptr + (k >> 1)));
        __half2 h[8];
        p12_decode4_h2(sv.x, ev.x & 0xFFFFu, lut, h[0], h[1]);
        p12_decode4_h2(sv.y, ev.x >> 16, lut, h[2], h[3]);
        p12_decode4_h2(sv.z, ev.y & 0xFFFFu, lut, h[4], h[5]);
        p12_decode4_h2(sv.w, ev.y >> 16, lut, h[6], h[7]);
        *reinterpret_cast<uint4*>(s_w_dst) = *reinterpret_cast<uint4*>(&h[0]);
        *reinterpret_cast<uint4*>(s_w_dst + 8) = *reinterpret_cast<uint4*>(&h[4]);
      } else {
        *reinterpret_cast<uint4*>(s_w_dst) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(s_w_dst + 8) = make_uint4(0u, 0u, 0u, 0u);
      }

      __syncthreads();

      if (do_m0) {
        const int k_steps = (k_rem >= 64) ? 4 : (k_rem >> 4);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          if (ks < k_steps) {
            const int ko = ks << 4;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, &smem.tile.w[h_off][ko], LD);
            wmma::load_matrix_sync(fa, &smem.tile.a[m_off][ko], LD);
            wmma::mma_sync(acc[0][0], fa, fb, acc[0][0]);
            if (do_m1) {
              wmma::load_matrix_sync(fa, &smem.tile.a[m_off + 16][ko], LD);
              wmma::mma_sync(acc[1][0], fa, fb, acc[1][0]);
            }
            wmma::load_matrix_sync(fb, &smem.tile.w[h_off + 16][ko], LD);
            wmma::load_matrix_sync(fa, &smem.tile.a[m_off][ko], LD);
            wmma::mma_sync(acc[0][1], fa, fb, acc[0][1]);
            if (do_m1) {
              wmma::load_matrix_sync(fa, &smem.tile.a[m_off + 16][ko], LD);
              wmma::mma_sync(acc[1][1], fa, fb, acc[1][1]);
            }
          }
        }
      }

      __syncthreads();
    }

    if (do_m0 && inv_scale != 1.0f) {
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ti = 0; ti < acc[mi][0].num_elements; ++ti) {
          acc[mi][0].x[ti] *= inv_scale;
          acc[mi][1].x[ti] *= inv_scale;
        }
      }
    }
  } else {
    int prev_max_e = 0;
    P12Lut4 lut;
    int lut_shift = 0;
    while (p12_next_lut_window(lut_raw, prev_max_e, lut, lut_shift, prev_max_e)) {
      const float inv_scale = (lut_shift == 0) ? 1.0f : p12_pow2_f32(-lut_shift);
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> cur[2][2];
      wmma::fill_fragment(cur[0][0], 0.0f);
      wmma::fill_fragment(cur[0][1], 0.0f);
      wmma::fill_fragment(cur[1][0], 0.0f);
      wmma::fill_fragment(cur[1][1], 0.0f);

      for (int k = 0; k < N; k += 64) {
        const int k_rem = N - k;
        const bool ak_ok = (am_k < k_rem);
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
          const int mr = am_row0 + (step << 5);
          if (mr < cnt && ak_ok) {
            *reinterpret_cast<uint4*>(&smem.tile.a[mr][am_k]) =
                __ldg(reinterpret_cast<const uint4*>(act_sorted + (size_t)(st + mr) * N + k + am_k));
          } else {
            *reinterpret_cast<uint4*>(&smem.tile.a[mr][am_k]) = make_uint4(0u, 0u, 0u, 0u);
          }
        }

        if (w_valid && (w_k < k_rem)) {
          const uint4 sv = p12_ld_stream_u4(reinterpret_cast<const uint4*>(w_sm_ptr + k));
          const uint2 ev = p12_ld_stream_u2(reinterpret_cast<const uint2*>(w_ex_ptr + (k >> 1)));
          __half2 h[8];
          p12_decode4_h2(sv.x, ev.x & 0xFFFFu, lut, h[0], h[1]);
          p12_decode4_h2(sv.y, ev.x >> 16, lut, h[2], h[3]);
          p12_decode4_h2(sv.z, ev.y & 0xFFFFu, lut, h[4], h[5]);
          p12_decode4_h2(sv.w, ev.y >> 16, lut, h[6], h[7]);
          *reinterpret_cast<uint4*>(s_w_dst) = *reinterpret_cast<uint4*>(&h[0]);
          *reinterpret_cast<uint4*>(s_w_dst + 8) = *reinterpret_cast<uint4*>(&h[4]);
        } else {
          *reinterpret_cast<uint4*>(s_w_dst) = make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(s_w_dst + 8) = make_uint4(0u, 0u, 0u, 0u);
        }

        __syncthreads();

        if (do_m0) {
          const int k_steps = (k_rem >= 64) ? 4 : (k_rem >> 4);
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            if (ks < k_steps) {
              const int ko = ks << 4;
              wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
              wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
              wmma::load_matrix_sync(fb, &smem.tile.w[h_off][ko], LD);
              wmma::load_matrix_sync(fa, &smem.tile.a[m_off][ko], LD);
              wmma::mma_sync(cur[0][0], fa, fb, cur[0][0]);
              if (do_m1) {
                wmma::load_matrix_sync(fa, &smem.tile.a[m_off + 16][ko], LD);
                wmma::mma_sync(cur[1][0], fa, fb, cur[1][0]);
              }
              wmma::load_matrix_sync(fb, &smem.tile.w[h_off + 16][ko], LD);
              wmma::load_matrix_sync(fa, &smem.tile.a[m_off][ko], LD);
              wmma::mma_sync(cur[0][1], fa, fb, cur[0][1]);
              if (do_m1) {
                wmma::load_matrix_sync(fa, &smem.tile.a[m_off + 16][ko], LD);
                wmma::mma_sync(cur[1][1], fa, fb, cur[1][1]);
              }
            }
          }
        }

        __syncthreads();
      }

      if (do_m0) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          #pragma unroll
          for (int ti = 0; ti < acc[mi][0].num_elements; ++ti) {
            acc[mi][0].x[ti] = fmaf(cur[mi][0].x[ti], inv_scale, acc[mi][0].x[ti]);
            acc[mi][1].x[ti] = fmaf(cur[mi][1].x[ti], inv_scale, acc[mi][1].x[ti]);
          }
        }
      }
    }
  }

  if (!do_m0) return;

  // Each of the 32 lanes owns 1 output row h_out = h_base + h_off + lane.
  const int h_out = h_base + h_off + lane;
  int es = 0, ee = 0;
  if (w2_rowptr != nullptr && h_out < H) {
    const int gr = e * H + h_out;
    es = __ldg(w2_rowptr + gr);
    ee = __ldg(w2_rowptr + gr + 1);
  }
  const bool warp_has_esc = (__any_sync(0xFFFFFFFFu, es < ee) != 0);

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int m_base = m_off + (mi << 4);
    if (m_base >= cnt) break;
    wmma::store_matrix_sync(&smem.ep[wid][0][0], acc[mi][0], 32, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.ep[wid][0][16], acc[mi][1], 32, wmma::mem_row_major);
    __syncwarp();

    if (warp_has_esc && es < ee) {
      for (int i = es; i < ee; ++i) {
        const int col = __ldg(w2_ecol + i);
        const float ev = __ldg(w2_eval + i);
        for (int lm = 0; lm < 16; ++lm) {
          if (m_base + lm < cnt) {
            const float av = __half2float(__ldg(act_sorted + (size_t)(st + m_base + lm) * N + col));
            smem.ep[wid][lm][lane] = fmaf(ev, av, smem.ep[wid][lm][lane]);
          }
        }
      }
    }

    if (h_out < H) {
      #pragma unroll
      for (int lm = 0; lm < 16; ++lm) {
        const int m = m_base + lm;
        if (m < cnt) {
          y_sorted[(size_t)(st + m) * H + h_out] = __float2half(smem.ep[wid][lm][lane]);
        }
      }
    }
    __syncwarp();
  }
}

#endif  // !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)


template <bool IS_BF16>
static inline void launch_moe_ungrouped(
    const void* w13_sm, const void* w13_ex, const void* w13_rowptr, const void* w13_ecol,
    const void* w13_eval, const void* w13_luts,
    const void* w2_sm, const void* w2_ex, const void* w2_rowptr, const void* w2_ecol,
    const void* w2_eval, const void* w2_luts,
    const void* x, const void* topk_ids, const void* topk_weights,
    void* mid, void* out,
    int M, int E, int H, int N, int top_k, int act_type, cudaStream_t s) {
  if (H >= 512 && (H & 511) == 0) {
    p12_launch_pdl(k_p12_moe_w13_act_t<IS_BF16, 32>, dim3((N + 3) >> 2, top_k, M), 128, 0, s,
        (const uint8_t*)w13_sm, (const uint8_t*)w13_ex, (const int*)w13_rowptr,
        (const int*)w13_ecol, (const float*)w13_eval, (const uint8_t*)w13_luts,
        (const uint16_t*)x, (const int*)topk_ids, (uint16_t*)mid,
        E, N, H, top_k, act_type);
  } else {
    p12_launch_pdl(k_p12_moe_w13_act_t<IS_BF16, 16>, dim3((N + 7) >> 3, top_k, M), 128, 0, s,
        (const uint8_t*)w13_sm, (const uint8_t*)w13_ex, (const int*)w13_rowptr,
        (const int*)w13_ecol, (const float*)w13_eval, (const uint8_t*)w13_luts,
        (const uint16_t*)x, (const int*)topk_ids, (uint16_t*)mid,
        E, N, H, top_k, act_type);
  }
  if (N <= 128 || N == 256) {
    p12_launch_pdl(k_p12_moe_w2_reduce_t<IS_BF16, 8>, dim3((H + 15) >> 4, M), 128, 0, s,
        (const uint8_t*)w2_sm, (const uint8_t*)w2_ex, (const int*)w2_rowptr,
        (const int*)w2_ecol, (const float*)w2_eval, (const uint8_t*)w2_luts,
        (const uint16_t*)mid, (const int*)topk_ids, (const float*)topk_weights,
        (uint16_t*)out, E, H, N, top_k);
  } else {
    p12_launch_pdl(k_p12_moe_w2_reduce_t<IS_BF16, 16>, dim3((H + 7) >> 3, M), 128, 0, s,
        (const uint8_t*)w2_sm, (const uint8_t*)w2_ex, (const int*)w2_rowptr,
        (const int*)w2_ecol, (const float*)w2_eval, (const uint8_t*)w2_luts,
        (const uint16_t*)mid, (const int*)topk_ids, (const float*)topk_weights,
        (uint16_t*)out, E, H, N, top_k);
  }
}

template <bool IS_BF16>
static inline void launch_moe_grouped(
    const void* w13_sm, const void* w13_ex, const void* w13_rowptr, const void* w13_ecol,
    const void* w13_eval, const void* w13_luts,
    const void* w2_sm, const void* w2_ex, const void* w2_rowptr, const void* w2_ecol,
    const void* w2_eval, const void* w2_luts,
    const void* x, const void* topk_ids, const void* topk_weights,
    void* mid, void* out, void* ws_i32, void* pair_out,
    int M, int E, int H, int N, int top_k, int act_type, cudaStream_t s) {
  const int n_pairs = M * top_k;
  if (M <= 1 || E > 1024 || ws_i32 == nullptr || pair_out == nullptr) {
    launch_moe_ungrouped<IS_BF16>(
        w13_sm, w13_ex, w13_rowptr, w13_ecol, w13_eval, w13_luts,
        w2_sm, w2_ex, w2_rowptr, w2_ecol, w2_eval, w2_luts,
        x, topk_ids, topk_weights, mid, out, M, E, H, N, top_k, act_type, s);
    return;
  }
  const int max_u = (E < n_pairs) ? E : n_pairs;
  int* gexp = (int*)ws_i32;
  int* goff = gexp + max_u;
  int* gpairs = goff + (max_u + 1);
  int* gcount = gpairs + n_pairs;

  const int out_elems = M * H;
  p12_launch_pdl(k_p12_moe_group_build, dim3(1), dim3(256), 0, s,
      (const int*)topk_ids, n_pairs, E, gexp, goff, gpairs, gcount,
      (float*)pair_out, out_elems);

  if (H >= 512) {
    p12_launch_pdl(k_p12_moe_w13_grouped_t<IS_BF16, 32>, dim3((N + 3) >> 2, max_u), 128, 0, s,
        (const uint8_t*)w13_sm, (const uint8_t*)w13_ex, (const int*)w13_rowptr,
        (const int*)w13_ecol, (const float*)w13_eval, (const uint8_t*)w13_luts,
        (const uint16_t*)x, (const int*)gcount, (const int*)gexp, (const int*)goff, (const int*)gpairs,
        (uint16_t*)mid, N, H, top_k, act_type);
  } else {
    p12_launch_pdl(k_p12_moe_w13_grouped_t<IS_BF16, 16>, dim3((N + 7) >> 3, max_u), 128, 0, s,
        (const uint8_t*)w13_sm, (const uint8_t*)w13_ex, (const int*)w13_rowptr,
        (const int*)w13_ecol, (const float*)w13_eval, (const uint8_t*)w13_luts,
        (const uint16_t*)x, (const int*)gcount, (const int*)gexp, (const int*)goff, (const int*)gpairs,
        (uint16_t*)mid, N, H, top_k, act_type);
  }

  if (N <= 128 || N == 256) {
    p12_launch_pdl(k_p12_moe_w2_grouped_t<IS_BF16, 8>, dim3((H + 15) >> 4, max_u), 128, 0, s,
        (const uint8_t*)w2_sm, (const uint8_t*)w2_ex, (const int*)w2_rowptr,
        (const int*)w2_ecol, (const float*)w2_eval, (const uint8_t*)w2_luts,
        (const uint16_t*)mid, (const int*)gcount, (const int*)gexp, (const int*)goff, (const int*)gpairs,
        (const float*)topk_weights, (float*)pair_out, H, N, top_k);
  } else {
    p12_launch_pdl(k_p12_moe_w2_grouped_t<IS_BF16, 16>, dim3((H + 7) >> 3, max_u), 128, 0, s,
        (const uint8_t*)w2_sm, (const uint8_t*)w2_ex, (const int*)w2_rowptr,
        (const int*)w2_ecol, (const float*)w2_eval, (const uint8_t*)w2_luts,
        (const uint16_t*)mid, (const int*)gcount, (const int*)gexp, (const int*)goff, (const int*)gpairs,
        (const float*)topk_weights, (float*)pair_out, H, N, top_k);
  }

  p12_launch_pdl(k_p12_moe_f32_to_io_t<IS_BF16>, dim3((out_elems + 255) >> 8), 256, 0, s,
      (const float*)pair_out, (uint16_t*)out, out_elems);
}

extern "C" {
void p12_moe_fwd_h16(
    const void* w13_sm, const void* w13_ex, const void* w13_rowptr, const void* w13_ecol,
    const void* w13_eval, const void* w13_luts,
    const void* w2_sm, const void* w2_ex, const void* w2_rowptr, const void* w2_ecol,
    const void* w2_eval, const void* w2_luts,
    const void* x, const void* topk_ids, const void* topk_weights,
    void* mid, void* out,
    int M, int E, int H, int N, int top_k, int act_type, void* stream) {
  launch_moe_ungrouped<false>(
      w13_sm, w13_ex, w13_rowptr, w13_ecol, w13_eval, w13_luts,
      w2_sm, w2_ex, w2_rowptr, w2_ecol, w2_eval, w2_luts,
      x, topk_ids, topk_weights, mid, out, M, E, H, N, top_k, act_type, (cudaStream_t)stream);
}

void p12_moe_fwd_grouped_h16(
    const void* w13_sm, const void* w13_ex, const void* w13_rowptr, const void* w13_ecol,
    const void* w13_eval, const void* w13_luts,
    const void* w2_sm, const void* w2_ex, const void* w2_rowptr, const void* w2_ecol,
    const void* w2_eval, const void* w2_luts,
    const void* x, const void* topk_ids, const void* topk_weights,
    void* mid, void* out, void* ws_i32, void* pair_out,
    int M, int E, int H, int N, int top_k, int act_type, void* stream) {
  launch_moe_grouped<false>(
      w13_sm, w13_ex, w13_rowptr, w13_ecol, w13_eval, w13_luts,
      w2_sm, w2_ex, w2_rowptr, w2_ecol, w2_eval, w2_luts,
      x, topk_ids, topk_weights, mid, out, ws_i32, pair_out, M, E, H, N, top_k, act_type, (cudaStream_t)stream);
}

void p12_moe_fwd_bf16(
    const void* w13_sm, const void* w13_ex, const void* w13_rowptr, const void* w13_ecol,
    const void* w13_eval, const void* w13_luts,
    const void* w2_sm, const void* w2_ex, const void* w2_rowptr, const void* w2_ecol,
    const void* w2_eval, const void* w2_luts,
    const void* x, const void* topk_ids, const void* topk_weights,
    void* mid, void* out,
    int M, int E, int H, int N, int top_k, int act_type, void* stream) {
  launch_moe_ungrouped<true>(
      w13_sm, w13_ex, w13_rowptr, w13_ecol, w13_eval, w13_luts,
      w2_sm, w2_ex, w2_rowptr, w2_ecol, w2_eval, w2_luts,
      x, topk_ids, topk_weights, mid, out, M, E, H, N, top_k, act_type, (cudaStream_t)stream);
}

void p12_moe_fwd_grouped_bf16(
    const void* w13_sm, const void* w13_ex, const void* w13_rowptr, const void* w13_ecol,
    const void* w13_eval, const void* w13_luts,
    const void* w2_sm, const void* w2_ex, const void* w2_rowptr, const void* w2_ecol,
    const void* w2_eval, const void* w2_luts,
    const void* x, const void* topk_ids, const void* topk_weights,
    void* mid, void* out, void* ws_i32, void* pair_out,
    int M, int E, int H, int N, int top_k, int act_type, void* stream) {
  launch_moe_grouped<true>(
      w13_sm, w13_ex, w13_rowptr, w13_ecol, w13_eval, w13_luts,
      w2_sm, w2_ex, w2_rowptr, w2_ecol, w2_eval, w2_luts,
      x, topk_ids, topk_weights, mid, out, ws_i32, pair_out, M, E, H, N, top_k, act_type, (cudaStream_t)stream);
}

void p12_moe_unpack_expert_h16(
    const void* sm, const void* ex, const void* rowptr, const void* ecol,
    const void* eval, const void* exp_luts, void* out,
    int expert_id, int rows, int cols, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  size_t n16 = ((size_t)rows * cols) >> 4;
  p12_launch_pdl(k_p12_unpack_expert_vec16, dim3((unsigned)((n16 + 255) / 256)), 256, 0, s,
      (const uint8_t*)sm, (const uint8_t*)ex, (const uint8_t*)exp_luts,
      (__half*)out, expert_id, n16);
  if (rowptr != nullptr) {
    p12_launch_pdl(k_p12_esc_expert_h16, dim3((rows + 255) / 256), 256, 0, s,
        (const int*)rowptr, (const int*)ecol, (const float*)eval,
        (__half*)out, expert_id, rows, cols);
  }
}

void p12_moe_unpack_range_h16(
    const void* sm, const void* ex, const void* rowptr, const void* ecol,
    const void* eval, const void* exp_luts, void* out,
    int e_start, int e_count, int rows, int cols, void* stream) {
  if (e_count <= 0) return;
  cudaStream_t s = (cudaStream_t)stream;
  size_t n16 = ((size_t)rows * cols) >> 4;
  p12_launch_pdl(k_p12_unpack_range_vec16, dim3((unsigned)((n16 + 255) / 256), (unsigned)e_count), 256, 0, s,
      (const uint8_t*)sm, (const uint8_t*)ex, (const uint8_t*)exp_luts,
      (__half*)out, e_start, n16);
  if (rowptr != nullptr) {
    p12_launch_pdl(k_p12_esc_range_h16, dim3((unsigned)((rows + 255) / 256), (unsigned)e_count), 256, 0, s,
        (const int*)rowptr, (const int*)ecol, (const float*)eval,
        (__half*)out, e_start, rows, cols);
  }
}

void p12_moe_unpack_bf16_u16(
    const void* sm, const void* ex, const void* rowptr, const void* ecol,
    const void* eval, const void* exp_luts, void* out,
    int E, int rows, int cols, void* stream) {
  if (E <= 0) return;
  cudaStream_t s = (cudaStream_t)stream;
  size_t per_exp = (size_t)rows * cols;
  p12_launch_pdl(k_p12_moe_unpack_bf16_u16, dim3((unsigned)((per_exp + 255) / 256), (unsigned)E), 256, 0, s,
      (const uint8_t*)sm, (const uint8_t*)ex, (const uint8_t*)exp_luts,
      (uint16_t*)out, per_exp);
  if (rowptr != nullptr) {
    p12_launch_pdl(k_p12_moe_esc_bf16_u16, dim3((unsigned)((rows + 255) / 256), (unsigned)E), 256, 0, s,
        (const int*)rowptr, (const int*)ecol, (const float*)eval,
        (uint16_t*)out, rows, cols);
  }
}

void p12_moe_unpack_range_bf16(
    const void* sm, const void* ex, const void* rowptr, const void* ecol,
    const void* eval, const void* exp_luts, void* out,
    int e_start, int e_count, int rows, int cols, void* stream) {
  if (e_count <= 0) return;
  cudaStream_t s = (cudaStream_t)stream;
  size_t n16 = ((size_t)rows * cols) >> 4;
  p12_launch_pdl(k_p12_unpack_range_bf16_vec16, dim3((unsigned)((n16 + 255) / 256), (unsigned)e_count), 256, 0, s,
      (const uint8_t*)sm, (const uint8_t*)ex, (const uint8_t*)exp_luts,
      (uint16_t*)out, e_start, n16);
  if (rowptr != nullptr) {
    p12_launch_pdl(k_p12_esc_range_bf16, dim3((unsigned)((rows + 255) / 256), (unsigned)e_count), 256, 0, s,
        (const int*)rowptr, (const int*)ecol, (const float*)eval,
        (uint16_t*)out, e_start, rows, cols);
  }
}

void p12_moe_unpack_list_h16(
    const void* sm, const void* ex, const void* rowptr, const void* ecol,
    const void* eval, const void* exp_luts, const void* exp_ids, void* out,
    int e_count, int rows, int cols, void* stream) {
  if (e_count <= 0) return;
  cudaStream_t s = (cudaStream_t)stream;
  size_t n16 = ((size_t)rows * cols) >> 4;
  k_p12_unpack_list_vec16<<<dim3((unsigned)((n16 + 255) / 256), (unsigned)e_count), 256, 0, s>>>(
      (const uint8_t*)sm, (const uint8_t*)ex, (const uint8_t*)exp_luts,
      (const int*)exp_ids, (__half*)out, n16);
  if (rowptr != nullptr) {
    k_p12_esc_list_h16<<<dim3((unsigned)((rows + 255) / 256), (unsigned)e_count), 256, 0, s>>>(
        (const int*)rowptr, (const int*)ecol, (const float*)eval,
        (const int*)exp_ids, (__half*)out, rows, cols);
  }
}

void p12_moe_pad_x_h16(
    const void* x_sorted, const void* exp_starts, const void* exp_counts,
    void* x_pad, int ec, int max_c, int H, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  int H8 = H >> 3;
  k_moe_pad_x_h16<<<dim3((H8 + 127) / 128, max_c, ec), 128, 0, s>>>(
      (const __half*)x_sorted, (const int*)exp_starts, (const int*)exp_counts,
      (__half*)x_pad, ec, max_c, H);
}

void p12_moe_act_pad_h16(
    const void* gu, void* act, const void* exp_counts,
    int ec, int max_c, int N, int act_type, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  k_moe_act_pad_h16<<<dim3((N + 127) / 128, max_c, ec), 128, 0, s>>>(
      (const __half*)gu, (__half*)act, (const int*)exp_counts,
      ec, max_c, N, act_type);
}

void p12_moe_unpad_y_h16(
    const void* y_pad, const void* exp_starts, const void* exp_counts,
    void* y_sorted, int ec, int max_c, int H, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  int H8 = H >> 3;
  k_moe_unpad_y_h16<<<dim3((H8 + 127) / 128, max_c, ec), 128, 0, s>>>(
      (const __half*)y_pad, (const int*)exp_starts, (const int*)exp_counts,
      (__half*)y_sorted, ec, max_c, H);
}


void p12_moe_prefill_wmma_h16_ex(
    const void* w13_sm, const void* w13_ex, const void* w13_rowptr, const void* w13_ecol,
    const void* w13_eval, const void* w13_luts,
    const void* w2_sm, const void* w2_ex, const void* w2_rowptr, const void* w2_ecol,
    const void* w2_eval, const void* w2_luts,
    const void* x_sorted, void* act_sorted, void* y_sorted,
    const void* tile_e, const void* tile_st, const void* tile_cnt,
    int num_tiles, int H, int N, int act_type, int mw_mask, void* stream) {
  if (num_tiles <= 0) return;
  cudaStream_t s = (cudaStream_t)stream;
  if (mw_mask & 1) {
    k_p12_moe_w13_act_wmma_h16<true><<<dim3((unsigned)((N + 31) / 32), (unsigned)num_tiles), 256, 0, s>>>(
        (const uint8_t*)w13_sm, (const uint8_t*)w13_ex, (const int*)w13_rowptr,
        (const int*)w13_ecol, (const float*)w13_eval, (const uint8_t*)w13_luts,
        (const __half*)x_sorted, (const int*)tile_e, (const int*)tile_st, (const int*)tile_cnt,
        (__half*)act_sorted, N, H, act_type);
  } else {
    k_p12_moe_w13_act_wmma_h16<false><<<dim3((unsigned)((N + 31) / 32), (unsigned)num_tiles), 256, 0, s>>>(
        (const uint8_t*)w13_sm, (const uint8_t*)w13_ex, (const int*)w13_rowptr,
        (const int*)w13_ecol, (const float*)w13_eval, (const uint8_t*)w13_luts,
        (const __half*)x_sorted, (const int*)tile_e, (const int*)tile_st, (const int*)tile_cnt,
        (__half*)act_sorted, N, H, act_type);
  }
  if (mw_mask & 2) {
    k_p12_moe_w2_wmma_h16<true><<<dim3((unsigned)((H + 63) / 64), (unsigned)num_tiles), 256, 0, s>>>(
        (const uint8_t*)w2_sm, (const uint8_t*)w2_ex, (const int*)w2_rowptr,
        (const int*)w2_ecol, (const float*)w2_eval, (const uint8_t*)w2_luts,
        (const __half*)act_sorted, (const int*)tile_e, (const int*)tile_st, (const int*)tile_cnt,
        (__half*)y_sorted, H, N);
  } else {
    k_p12_moe_w2_wmma_h16<false><<<dim3((unsigned)((H + 63) / 64), (unsigned)num_tiles), 256, 0, s>>>(
        (const uint8_t*)w2_sm, (const uint8_t*)w2_ex, (const int*)w2_rowptr,
        (const int*)w2_ecol, (const float*)w2_eval, (const uint8_t*)w2_luts,
        (const __half*)act_sorted, (const int*)tile_e, (const int*)tile_st, (const int*)tile_cnt,
        (__half*)y_sorted, H, N);
  }
}

void p12_moe_prefill_wmma_h16(
    const void* w13_sm, const void* w13_ex, const void* w13_rowptr, const void* w13_ecol,
    const void* w13_eval, const void* w13_luts,
    const void* w2_sm, const void* w2_ex, const void* w2_rowptr, const void* w2_ecol,
    const void* w2_eval, const void* w2_luts,
    const void* x_sorted, void* act_sorted, void* y_sorted,
    const void* tile_e, const void* tile_st, const void* tile_cnt,
    int num_tiles, int H, int N, int act_type, void* stream) {
  p12_moe_prefill_wmma_h16_ex(
      w13_sm, w13_ex, w13_rowptr, w13_ecol, w13_eval, w13_luts,
      w2_sm, w2_ex, w2_rowptr, w2_ecol, w2_eval, w2_luts,
      x_sorted, act_sorted, y_sorted, tile_e, tile_st, tile_cnt,
      num_tiles, H, N, act_type, 0, stream);
}

void p12_moe_gather_reduce_h16(
    const void* y_sorted, const void* order, void* inv_order,
    const void* topk_weights, void* out, int M, int H, int top_k, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  int T = M * top_k;
  k_invert_perm_i32<<<(T + 255) / 256, 256, 0, s>>>((const int*)order, (int*)inv_order, T);
  int H2 = H >> 1;
  k_moe_gather_reduce_h16<<<dim3((H2 + 255) / 256, M), 256, 0, s>>>(
      (const __half*)y_sorted, (const int*)inv_order, (const float*)topk_weights,
      (__half*)out, M, H, top_k);
}
}
