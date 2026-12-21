// SPDX-License-Identifier: Apache-2.0
// LLM-Fold12 (P12) Lossless 12-bit BF16 Linear for SM70 (Tesla V100).
// - Decode (M <= 12): warp-per-row 128-bit coalesced GEMV, 4-wide __byte_perm PRMT LUT decode,
//   exact FP32 FMA accumulation, CSR escape addition, zero local memory spill.
// - Prefill (M > 12): tiled 128-bit unpack to FP16 workspace + cuBLASLt FP16 GEMM (FP32 acc).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "../common/sm70_common.cuh"
#include "dense_tiled_hmma.cuh"
#include "fp16_gemm_common.cuh"
#include "onecat/ops_gemm.h"
#include <cuda_fp16.h>
#include <stdint.h>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::warp_reduce_sum;

struct P12Lut4 {
  uint32_t w0;
  uint32_t w1;
  uint32_t w2;
  uint32_t w3;
};

__device__ __forceinline__ P12Lut4 p12_load_lut4(const uint8_t* exp_lut) {
  const uint4 v = __ldg(reinterpret_cast<const uint4*>(exp_lut));
  return P12Lut4{v.x, v.y, v.z, v.w};
}

__device__ __forceinline__ uint32_t p12_lut_exp4(uint32_t c4, P12Lut4 lut) {
  const uint32_t sel = c4 & 0x7777u;
  const uint32_t e_lo = __byte_perm(lut.w0, lut.w1, sel);
  const uint32_t e_hi = __byte_perm(lut.w2, lut.w3, sel);
  const uint32_t m = __byte_perm(0u, 0xFFFFFFFFu, (c4 >> 1) & 0x4444u);
  return (e_lo & ~m) | (e_hi & m);
}

__device__ __forceinline__ void p12_decode4_f32(
    uint32_t sm4, uint32_t c4, P12Lut4 lut,
    float& w0, float& w1, float& w2, float& w3) {
  const uint32_t exp4 = p12_lut_exp4(c4, lut);
  const uint32_t sm01 = __byte_perm(sm4, 0u, 0x4140u);
  const uint32_t ex01 = __byte_perm(exp4, 0u, 0x4140u);
  const uint32_t bf01 = ((sm01 & 0x00800080u) << 8) | (ex01 << 7) | (sm01 & 0x007F007Fu);
  const uint32_t sm23 = __byte_perm(sm4, 0u, 0x4342u);
  const uint32_t ex23 = __byte_perm(exp4, 0u, 0x4342u);
  const uint32_t bf23 = ((sm23 & 0x00800080u) << 8) | (ex23 << 7) | (sm23 & 0x007F007Fu);
  w0 = __uint_as_float(bf01 << 16);
  w1 = __uint_as_float(bf01 & 0xFFFF0000u);
  w2 = __uint_as_float(bf23 << 16);
  w3 = __uint_as_float(bf23 & 0xFFFF0000u);
}

__device__ __forceinline__ void p12_decode4_h2(
    uint32_t sm4, uint32_t c4, P12Lut4 lut, __half2& h01, __half2& h23) {
  float w0, w1, w2, w3;
  p12_decode4_f32(sm4, c4, lut, w0, w1, w2, w3);
  h01 = __floats2half2_rn(w0, w1);
  h23 = __floats2half2_rn(w2, w3);
}

template <int M_BATCH>
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 8 : (M_BATCH <= 5 ? 6 : 4))
k_gemv_p12_h16_vec16(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int rows,
    int cols,
    int has_escapes) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;

  const P12Lut4 lut = p12_load_lut4(exp_lut);
  const int n16 = cols >> 4;
  const int n8 = cols >> 3;
  const uint4* a16 = reinterpret_cast<const uint4*>(sm + (size_t)r * cols);
  const uint2* e16 = reinterpret_cast<const uint2*>(ex + (size_t)r * (cols >> 1));

  float acc[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

  if constexpr (M_BATCH == 1) {
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    float a = 0.0f;
    for (int q = lane; q < n16; q += 32) {
      const uint4 v4 = __ldg(a16 + q);
      const uint2 c2 = __ldg(e16 + q);
      const uint4 xv0 = __ldg(x8 + (q << 1));
      const uint4 xv1 = __ldg(x8 + (q << 1) + 1);
      const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
      const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
      float w0, w1, w2, w3;
      float2 f0, f1;

      p12_decode4_f32(v4.x, c2.x & 0xFFFFu, lut, w0, w1, w2, w3);
      f0 = __half22float2(xh0[0]); f1 = __half22float2(xh0[1]);
      a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a); a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);

      p12_decode4_f32(v4.y, c2.x >> 16, lut, w0, w1, w2, w3);
      f0 = __half22float2(xh0[2]); f1 = __half22float2(xh0[3]);
      a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a); a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);

      p12_decode4_f32(v4.z, c2.y & 0xFFFFu, lut, w0, w1, w2, w3);
      f0 = __half22float2(xh1[0]); f1 = __half22float2(xh1[1]);
      a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a); a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);

      p12_decode4_f32(v4.w, c2.y >> 16, lut, w0, w1, w2, w3);
      f0 = __half22float2(xh1[2]); f1 = __half22float2(xh1[3]);
      a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a); a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);
    }
    acc[0] = a;
  } else if constexpr (M_BATCH <= 6) {
    const uint4* x8_base = reinterpret_cast<const uint4*>(x);
    for (int q = lane; q < n16; q += 32) {
      const uint4 v4 = __ldg(a16 + q);
      const uint2 c2 = __ldg(e16 + q);
      float w0, w1, w2, w3, w4, w5, w6, w7;

      p12_decode4_f32(v4.x, c2.x & 0xFFFFu, lut, w0, w1, w2, w3);
      p12_decode4_f32(v4.y, c2.x >> 16, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint4 xv = __ldg(x8_base + (size_t)m * n8 + (q << 1));
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        float2 f0 = __half22float2(xh[0]);
        float2 f1 = __half22float2(xh[1]);
        float2 f2 = __half22float2(xh[2]);
        float2 f3 = __half22float2(xh[3]);
        float a = acc[m];
        a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a);
        a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);
        a = fmaf(w4, f2.x, a); a = fmaf(w5, f2.y, a);
        a = fmaf(w6, f3.x, a); a = fmaf(w7, f3.y, a);
        acc[m] = a;
      }

      p12_decode4_f32(v4.z, c2.y & 0xFFFFu, lut, w0, w1, w2, w3);
      p12_decode4_f32(v4.w, c2.y >> 16, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint4 xv = __ldg(x8_base + (size_t)m * n8 + (q << 1) + 1);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        float2 f0 = __half22float2(xh[0]);
        float2 f1 = __half22float2(xh[1]);
        float2 f2 = __half22float2(xh[2]);
        float2 f3 = __half22float2(xh[3]);
        float a = acc[m];
        a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a);
        a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);
        a = fmaf(w4, f2.x, a); a = fmaf(w5, f2.y, a);
        a = fmaf(w6, f3.x, a); a = fmaf(w7, f3.y, a);
        acc[m] = a;
      }
    }
  } else {
    const int n4 = cols >> 2;
    const uint2* x4_base = reinterpret_cast<const uint2*>(x);
    for (int q = lane; q < n16; q += 32) {
      const uint4 v4 = __ldg(a16 + q);
      const uint2 c2 = __ldg(e16 + q);
      const uint32_t va[4] = {v4.x, v4.y, v4.z, v4.w};
      const uint32_t ca[4] = {c2.x & 0xFFFFu, c2.x >> 16, c2.y & 0xFFFFu, c2.y >> 16};
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        float w0, w1, w2, w3;
        p12_decode4_f32(va[sub], ca[sub], lut, w0, w1, w2, w3);
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          const uint2 xv = __ldg(x4_base + (size_t)m * n4 + (q << 2) + sub);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
          float a = acc[m];
          a = fmaf(w0, f0.x, a); a = fmaf(w1, f0.y, a);
          a = fmaf(w2, f1.x, a); a = fmaf(w3, f1.y, a);
          acc[m] = a;
        }
      }
    }
  }

  // CSR escapes (parallel across warp lanes)
  if (has_escapes && rowptr != nullptr) {
    const int s0 = __ldg(rowptr + r);
    const int s1 = __ldg(rowptr + r + 1);
    for (int i = s0 + lane; i < s1; i += 32) {
      const int c = __ldg(ecol + i);
      const float v = __ldg(eval + i);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = fmaf(v, __half2float(__ldg(x + (size_t)m * cols + c)), acc[m]);
      }
    }
  }

  const float b = (bias != nullptr) ? __half2float(__ldg(bias + r)) : 0.0f;
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float s = warp_reduce_sum(acc[m]);
    if (lane == 0) {
      y[(size_t)m * rows + r] = __float2half_rn(s + b);
    }
  }
}

__global__ void __launch_bounds__(256, 4)
k_esc_p12_h16_range(
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    __half* __restrict__ out,
    int row_offset,
    int num_rows,
    int cols) {
  const int lr = blockIdx.x * blockDim.x + threadIdx.x;
  if (lr >= num_rows) return;
  const int r = row_offset + lr;
  const int s0 = __ldg(rowptr + r);
  const int s1 = __ldg(rowptr + r + 1);
  for (int i = s0; i < s1; ++i) {
    out[(size_t)lr * cols + __ldg(ecol + i)] = __float2half_rn(__ldg(eval + i));
  }
}

__global__ void __launch_bounds__(256, 8)
k_unpack_p12_h16_vec8(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    __half* __restrict__ out,
    size_t n8) {
  const size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= n8) return;
  const P12Lut4 lut = p12_load_lut4(exp_lut);
  const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(sm) + q);
  const uint32_t c1 = __ldg(reinterpret_cast<const uint32_t*>(ex) + q);
  __half2 h[4];
  p12_decode4_h2(v2.x, c1 & 0xFFFFu, lut, h[0], h[1]);
  p12_decode4_h2(v2.y, c1 >> 16, lut, h[2], h[3]);
  reinterpret_cast<uint4*>(out)[q] = *reinterpret_cast<uint4*>(&h[0]);
}

__global__ void __launch_bounds__(256, 4)
k_esc_p12_gemm_add(
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int m,
    int n,
    int k) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n) return;
  const int s0 = __ldg(rowptr + r);
  const int s1 = __ldg(rowptr + r + 1);
  if (s0 >= s1) return;
  for (int row_m = 0; row_m < m; ++row_m) {
    float acc = __half2float(y[(size_t)row_m * n + r]);
    const __half* xm = x + (size_t)row_m * k;
    for (int i = s0; i < s1; ++i) {
      acc = fmaf(__ldg(eval + i), __half2float(__ldg(xm + __ldg(ecol + i))), acc);
    }
    y[(size_t)row_m * n + r] = __float2half_rn(acc);
  }
}

__global__ void __launch_bounds__(256, 4)
k_add_bias_tile_h16(
    __half* __restrict__ y,
    const __half* __restrict__ bias,
    int m,
    int n_total,
    int r0,
    int rn) {
  const size_t total = (size_t)m * (size_t)rn;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int row = (int)(idx / (size_t)rn);
  const int col = (int)(idx % (size_t)rn);
  const size_t out_idx = (size_t)row * (size_t)n_total + (size_t)(r0 + col);
  y[out_idx] = __float2half_rn(__half2float(y[out_idx]) + __half2float(__ldg(bias + r0 + col)));
}


__device__ __forceinline__ uint4 p12_load8_h16(
    const uint8_t* __restrict__ sm_row,
    const uint8_t* __restrict__ ex_row,
    size_t col8,
    P12Lut4 lut) {
  const uint2 sm8 = __ldcs(reinterpret_cast<const uint2*>(sm_row + col8));
  const uint32_t ex4 = __ldcs(reinterpret_cast<const uint32_t*>(ex_row + (col8 >> 1)));
  __half2 h0, h1, h2, h3;
  p12_decode4_h2(sm8.x, ex4 & 0xFFFFu, lut, h0, h1);
  p12_decode4_h2(sm8.y, ex4 >> 16, lut, h2, h3);
  uint4 out;
  out.x = *reinterpret_cast<const uint32_t*>(&h0);
  out.y = *reinterpret_cast<const uint32_t*>(&h1);
  out.z = *reinterpret_cast<const uint32_t*>(&h2);
  out.w = *reinterpret_cast<const uint32_t*>(&h3);
  return out;
}

// SM70 Volta HMMA884 TensorCore decode/verify kernel for P12 (2 <= M <= 8, N%32==0, K%64==0).
// TileN=32, BK=128 (with exact K%128==64 tail), 8 warps = 256 threads/CTA,
// 2-stage double-buffered XOR-swizzled 20 KiB SMEM -> 4 CTAs/SM, lmem == 0.
__global__ void __launch_bounds__(256, 4)
k_p12_hmma_bk128_n32_m8(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ c,
    int m,
    int n,
    int k,
    int has_escapes) {
  __shared__ __align__(16) uint4 smem_u4[1280];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);

  const P12Lut4 lut = p12_load_lut4(exp_lut);
  const int n_steps = k >> 7;
  const bool do_tail64 = ((k & 64) != 0);

  const int b_r0 = tid >> 4;
  const int b_u4 = tid & 15;
  const int b_c8 = b_u4 << 3;
  const int b_swz = (b_r0 & 7) ^ ((b_r0 & 8) >> 1);
  const int wr_b0 = (b_r0 << 4) | (b_u4 ^ b_swz);
  const int wr_a = (b_r0 << 4) | (b_u4 ^ b_r0);

  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = (quad << 3) | r;
  const int col_swz = r ^ ((quad & 1) << 2);
  const int kw_u4 = warp << 1;
  const int rd_b0 = (col << 4) | (kw_u4 ^ col_swz);
  const int rd_a0 = (r << 4) | (kw_u4 ^ r);

  const int row0 = tile * 32 + b_r0;
  const int row1 = row0 + 16;
  const uint8_t* sm_r0 = sm + static_cast<size_t>(row0) * k;
  const uint8_t* ex_r0 = ex + static_cast<size_t>(row0) * (k >> 1);
  const uint8_t* sm_r1 = sm + static_cast<size_t>(row1) * k;
  const uint8_t* ex_r1 = ex + static_cast<size_t>(row1) * (k >> 1);
  const __half* a_ptr = (tid < 128 && b_r0 < m)
                            ? (a + static_cast<size_t>(b_r0) * k + b_c8)
                            : nullptr;

  if (tid < 128 && b_r0 >= m) {
    smem_u4[1024 + wr_a] = make_uint4(0u, 0u, 0u, 0u);
    smem_u4[1152 + wr_a] = make_uint4(0u, 0u, 0u, 0u);
  }
  size_t k_off = static_cast<size_t>(b_c8);
  if (n_steps > 0) {
    smem_u4[wr_b0] = p12_load8_h16(sm_r0, ex_r0, k_off, lut);
    smem_u4[wr_b0 + 256] = p12_load8_h16(sm_r1, ex_r1, k_off, lut);
    if (a_ptr != nullptr) {
      smem_u4[1024 + wr_a] = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
  }
  __syncthreads();

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
  int sb_cur = 0;
  int sa_cur = 1024;

  for (int st = 1; st < n_steps; ++st) {
    k_off += 128u;
    const uint4 nb0 = p12_load8_h16(sm_r0, ex_r0, k_off, lut);
    const uint4 nb1 = p12_load8_h16(sm_r1, ex_r1, k_off, lut);
    uint4 na = make_uint4(0u, 0u, 0u, 0u);
    if (a_ptr != nullptr) {
      a_ptr += 128;
      na = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
    onecat::sm70::fp16_detail::hmma_k16_smem_step(
        smem_u4, sb_cur, sa_cur, rd_b0, rd_a0, c0, c1, c2, c3, c4, c5, c6, c7);
    const int sb_nxt = sb_cur ^ 512;
    const int sa_nxt = sa_cur ^ 128;
    smem_u4[sb_nxt + wr_b0] = nb0;
    smem_u4[sb_nxt + wr_b0 + 256] = nb1;
    if (a_ptr != nullptr) {
      smem_u4[sa_nxt + wr_a] = na;
    }
    __syncthreads();
    sb_cur = sb_nxt;
    sa_cur = sa_nxt;
  }

  if (n_steps > 0) {
    onecat::sm70::fp16_detail::hmma_k16_smem_step(
        smem_u4, sb_cur, sa_cur, rd_b0, rd_a0, c0, c1, c2, c3, c4, c5, c6, c7);
  }

  if (do_tail64) {
    const int sb_t = sb_cur ^ 512;
    const int sa_t = sa_cur ^ 128;
    const size_t tail_step = (n_steps > 0) ? 128u : 0u;
    if (b_u4 < 8) {
      smem_u4[sb_t + wr_b0] = p12_load8_h16(sm_r0, ex_r0, k_off + tail_step, lut);
      smem_u4[sb_t + wr_b0 + 256] = p12_load8_h16(sm_r1, ex_r1, k_off + tail_step, lut);
      if (a_ptr != nullptr) {
        smem_u4[sa_t + wr_a] = __ldg(reinterpret_cast<const uint4*>(a_ptr + tail_step));
      }
    }
    __syncthreads();
    if (warp < 4) {
      onecat::sm70::fp16_detail::hmma_k16_smem_step(
          smem_u4, sb_t, sa_t, rd_b0, rd_a0, c0, c1, c2, c3, c4, c5, c6, c7);
    }
  }

  __syncthreads();
  auto sred = reinterpret_cast<float (*)[8][32]>(smem_u4);
  const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int r_o = r_e | 2;
  const int col0 = (quad << 3) | (lane & 2);
  sred[warp][r_e][col0 + 0] = c0;
  sred[warp][r_e][col0 + 1] = c1;
  sred[warp][r_o][col0 + 0] = c2;
  sred[warp][r_o][col0 + 1] = c3;
  sred[warp][r_e][col0 + 4] = c4;
  sred[warp][r_e][col0 + 5] = c5;
  sred[warp][r_o][col0 + 4] = c6;
  sred[warp][r_o][col0 + 5] = c7;
  __syncthreads();

  const int elems = m * 32;
  if (tid < elems) {
    const int rr = tid >> 5;
    const int cc = tid & 31;
    const int out_col = tile * 32 + cc;
    float sum = ((sred[0][rr][cc] + sred[1][rr][cc]) +
                 (sred[2][rr][cc] + sred[3][rr][cc])) +
                ((sred[4][rr][cc] + sred[5][rr][cc]) +
                 (sred[6][rr][cc] + sred[7][rr][cc]));
    if (has_escapes) {
      const int p0 = __ldg(rowptr + out_col);
      const int p1 = __ldg(rowptr + out_col + 1);
      const __half* a_row = a + static_cast<size_t>(rr) * k;
      for (int p = p0; p < p1; ++p) {
        const int ec = __ldg(ecol + p);
        const float ev = __ldg(eval + p);
        sum = fmaf(ev, __half2float(__ldg(a_row + ec)), sum);
      }
    }
    if (bias != nullptr) {
      sum += __half2float(__ldg(bias + out_col));
    }
    c[static_cast<size_t>(rr) * n + out_col] = __float2half_rn(sum);
  }
}


// SM70 Volta HMMA884 TensorCore decode/verify kernel for small/medium-N P12
// (2 <= M <= 8, N <= 8192, N%8==0, K%128==0): TileN=8, BK=128, 4 warps = 128 threads,
// 8 KiB XOR-swizzled SMEM -> 8-12 CTAs/SM (32-48 warps/SM), lmem == 0.
// Templated on kHasEscapes and kPushWorld (0 = standard, 4 = fused 1-hop NVLink TP4 DirectPush).
template <bool kHasEscapes, int kPushWorld>
__global__ void __launch_bounds__(128, 8)
k_p12_hmma_bk128_n8_m8(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ c,
    uint4* s0_0, uint4* s0_1, uint4* s0_2,
    uint4* s1_0, uint4* s1_1, uint4* s1_2,
    const uint32_t* push_gen,
    int m,
    int n,
    int k) {
  __shared__ __align__(16) uint4 smem_u4[512];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int n_steps = k >> 7;

  const P12Lut4 lut = p12_load_lut4(exp_lut);

  const int b_r = tid >> 4;
  const int b_u4 = tid & 15;
  const int b_c8 = b_u4 << 3;
  const int b_swz = ((b_r & 3) << 1) | (b_r >> 2);
  const int wr_idx = (b_r << 4) | (b_u4 ^ b_swz);

  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int r_swz = ((r & 3) << 1) | (r >> 2);
  const int kw_u4 = (warp << 2) | q_split;
  const int rd_idx = (r << 4) | (kw_u4 ^ r_swz);

  const int row = tile * 8 + b_r;
  const uint8_t* sm_r = sm + static_cast<size_t>(row) * k;
  const uint8_t* ex_r = ex + static_cast<size_t>(row) * (k >> 1);
  const __half* a_ptr =
      (b_r < m) ? (a + static_cast<size_t>(b_r) * k + b_c8) : nullptr;

  if (a_ptr == nullptr) {
    smem_u4[256 + wr_idx] = make_uint4(0u, 0u, 0u, 0u);
    smem_u4[384 + wr_idx] = make_uint4(0u, 0u, 0u, 0u);
  }
  size_t k_off = static_cast<size_t>(b_c8);
  if (n_steps > 0) {
    smem_u4[wr_idx] = p12_load8_h16(sm_r, ex_r, k_off, lut);
    if (a_ptr != nullptr) {
      smem_u4[256 + wr_idx] = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
  }
  __syncthreads();

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
  int sb_cur = 0;
  int sa_cur = 256;

  for (int st = 1; st < n_steps; ++st) {
    k_off += 128u;
    const uint4 nb = p12_load8_h16(sm_r, ex_r, k_off, lut);
    uint4 na = make_uint4(0u, 0u, 0u, 0u);
    if (a_ptr != nullptr) {
      a_ptr += 128;
      na = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, sb_cur, sa_cur, rd_idx, rd_idx, c0, c1, c2, c3, c4, c5, c6, c7);
    const int sb_nxt = sb_cur ^ 128;
    const int sa_nxt = sa_cur ^ 128;
    smem_u4[sb_nxt + wr_idx] = nb;
    if (a_ptr != nullptr) {
      smem_u4[sa_nxt + wr_idx] = na;
    }
    __syncthreads();
    sb_cur = sb_nxt;
    sa_cur = sa_nxt;
  }

  if (n_steps > 0) {
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, sb_cur, sa_cur, rd_idx, rd_idx, c0, c1, c2, c3, c4, c5, c6, c7);
  }

  auto red4 = [](float v) -> float {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
  };
  c0 = red4(c0); c1 = red4(c1); c2 = red4(c2); c3 = red4(c3);
  c4 = red4(c4); c5 = red4(c5); c6 = red4(c6); c7 = red4(c7);

  __syncthreads();
  auto sred = reinterpret_cast<float (*)[8][8]>(smem_u4);
  if (q_split == 0) {
    const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int r_o = r_e | 2;
    const int col0 = lane & 2;
    sred[warp][r_e][col0 + 0] = c0;
    sred[warp][r_e][col0 + 1] = c1;
    sred[warp][r_o][col0 + 0] = c2;
    sred[warp][r_o][col0 + 1] = c3;
    sred[warp][r_e][col0 + 4] = c4;
    sred[warp][r_e][col0 + 5] = c5;
    sred[warp][r_o][col0 + 4] = c6;
    sred[warp][r_o][col0 + 5] = c7;
  }
  __syncthreads();

  if constexpr (kPushWorld == 4) {
    // Pack 8 halfs per row into smem_h[8][8] at smem_u4[256..263] and push 128-bit NVLink directly.
    auto smem_h = reinterpret_cast<__half*>(smem_u4 + 256);
    if (tid < m * 8) {
      const int rr = tid >> 3;
      const int cc = tid & 7;
      const int out_col = tile * 8 + cc;
      float sum = (sred[0][rr][cc] + sred[1][rr][cc]) +
                  (sred[2][rr][cc] + sred[3][rr][cc]);
      if constexpr (kHasEscapes) {
        const int p0 = __ldg(rowptr + out_col);
        const int p1 = __ldg(rowptr + out_col + 1);
        const __half* a_row = a + static_cast<size_t>(rr) * k;
        for (int p = p0; p < p1; ++p) {
          const int ec = __ldg(ecol + p);
          const float ev = __ldg(eval + p);
          sum = fmaf(ev, __half2float(__ldg(a_row + ec)), sum);
        }
      }
      if (bias != nullptr) {
        sum += __half2float(__ldg(bias + out_col));
      }
      smem_h[tid] = __float2half_rn(sum);
    }
    __syncthreads();
    if (tid < m) {
      const uint4 v = smem_u4[256 + tid];
      const size_t u4_idx = static_cast<size_t>(tid) * static_cast<size_t>(n >> 3) + static_cast<size_t>(tile);
      reinterpret_cast<uint4*>(c)[u4_idx] = v;
      const uint32_t slot = (onecat::sm70::nvfp4_detail::dp_ld_cv_u32(push_gen) + 1u) & 1u;
      const uint4 esc = onecat::sm70::dense_detail::dp_escape_u4(v);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(((slot == 0u) ? s0_0 : s1_0) + u4_idx, esc);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(((slot == 0u) ? s0_1 : s1_1) + u4_idx, esc);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(((slot == 0u) ? s0_2 : s1_2) + u4_idx, esc);
    }
  } else {
    if (tid < m * 8) {
      const int rr = tid >> 3;
      const int cc = tid & 7;
      const int out_col = tile * 8 + cc;
      float sum = (sred[0][rr][cc] + sred[1][rr][cc]) +
                  (sred[2][rr][cc] + sred[3][rr][cc]);
      if constexpr (kHasEscapes) {
        const int p0 = __ldg(rowptr + out_col);
        const int p1 = __ldg(rowptr + out_col + 1);
        const __half* a_row = a + static_cast<size_t>(rr) * k;
        for (int p = p0; p < p1; ++p) {
          const int ec = __ldg(ecol + p);
          const float ev = __ldg(eval + p);
          sum = fmaf(ev, __half2float(__ldg(a_row + ec)), sum);
        }
      }
      if (bias != nullptr) {
        sum += __half2float(__ldg(bias + out_col));
      }
      c[static_cast<size_t>(rr) * n + out_col] = __float2half_rn(sum);
    }
  }
}

bool launch_gemv_batch(
    const OnecatGemmP12Desc* d,
    const __half* x,
    __half* y,
    int m_batch,
    bool allow_fused_dp,
    cudaStream_t cu_stream) {
  const int has_esc_hmma = (d->num_escapes > 0 && d->rowptr != nullptr) ? 1 : 0;
  const bool prefer_vec16 = (m_batch <= 5) && (d->n >= 4096) && (d->k >= 4096);
  if (!prefer_vec16 && m_batch >= 2 && m_batch <= 8 && d->n <= 8192 && (d->n & 7) == 0 && (d->k & 127) == 0) {
    const bool fuse_dp4 = allow_fused_dp && d->dp_push_gen != nullptr && d->dp_world_size == 4;
    auto* s0_0 = static_cast<uint4*>(d->dp_slot0[0]);
    auto* s0_1 = static_cast<uint4*>(d->dp_slot0[1]);
    auto* s0_2 = static_cast<uint4*>(d->dp_slot0[2]);
    auto* s1_0 = static_cast<uint4*>(d->dp_slot1[0]);
    auto* s1_1 = static_cast<uint4*>(d->dp_slot1[1]);
    auto* s1_2 = static_cast<uint4*>(d->dp_slot1[2]);
    const auto* pg = static_cast<const uint32_t*>(d->dp_push_gen);
    if (fuse_dp4) {
      if (has_esc_hmma) {
        k_p12_hmma_bk128_n8_m8<true, 4><<<d->n / 8, 128, 0, cu_stream>>>(
            static_cast<const uint8_t*>(d->sm), static_cast<const uint8_t*>(d->ex),
            static_cast<const uint8_t*>(d->exp_lut), static_cast<const int32_t*>(d->rowptr),
            static_cast<const int32_t*>(d->ecol), static_cast<const float*>(d->eval),
            static_cast<const __half*>(d->bias), x, y,
            s0_0, s0_1, s0_2, s1_0, s1_1, s1_2, pg, m_batch, d->n, d->k);
      } else {
        k_p12_hmma_bk128_n8_m8<false, 4><<<d->n / 8, 128, 0, cu_stream>>>(
            static_cast<const uint8_t*>(d->sm), static_cast<const uint8_t*>(d->ex),
            static_cast<const uint8_t*>(d->exp_lut), nullptr, nullptr, nullptr,
            static_cast<const __half*>(d->bias), x, y,
            s0_0, s0_1, s0_2, s1_0, s1_1, s1_2, pg, m_batch, d->n, d->k);
      }
      return true;
    } else {
      if (has_esc_hmma) {
        k_p12_hmma_bk128_n8_m8<true, 0><<<d->n / 8, 128, 0, cu_stream>>>(
            static_cast<const uint8_t*>(d->sm), static_cast<const uint8_t*>(d->ex),
            static_cast<const uint8_t*>(d->exp_lut), static_cast<const int32_t*>(d->rowptr),
            static_cast<const int32_t*>(d->ecol), static_cast<const float*>(d->eval),
            static_cast<const __half*>(d->bias), x, y,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, m_batch, d->n, d->k);
      } else {
        k_p12_hmma_bk128_n8_m8<false, 0><<<d->n / 8, 128, 0, cu_stream>>>(
            static_cast<const uint8_t*>(d->sm), static_cast<const uint8_t*>(d->ex),
            static_cast<const uint8_t*>(d->exp_lut), nullptr, nullptr, nullptr,
            static_cast<const __half*>(d->bias), x, y,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, m_batch, d->n, d->k);
      }
      return false;
    }
  }
  if (!prefer_vec16 && m_batch >= 2 && m_batch <= 8 && (d->n & 31) == 0 && (d->k & 63) == 0) {
    k_p12_hmma_bk128_n32_m8<<<d->n / 32, 256, 0, cu_stream>>>(
        static_cast<const uint8_t*>(d->sm),
        static_cast<const uint8_t*>(d->ex),
        static_cast<const uint8_t*>(d->exp_lut),
        static_cast<const int32_t*>(d->rowptr),
        static_cast<const int32_t*>(d->ecol),
        static_cast<const float*>(d->eval),
        static_cast<const __half*>(d->bias),
        x,
        y,
        m_batch,
        d->n,
        d->k,
        has_esc_hmma);
    return false;
  }
  const dim3 grid(ceil_div(d->n, 4));
  const dim3 block(128);
  const auto* sm = static_cast<const uint8_t*>(d->sm);
  const auto* ex = static_cast<const uint8_t*>(d->ex);
  const auto* lut = static_cast<const uint8_t*>(d->exp_lut);
  const auto* rowptr = static_cast<const int32_t*>(d->rowptr);
  const auto* ecol = static_cast<const int32_t*>(d->ecol);
  const auto* eval = static_cast<const float*>(d->eval);
  const auto* bias = static_cast<const __half*>(d->bias);
  const int has_esc = (d->num_escapes > 0 && rowptr != nullptr) ? 1 : 0;
  switch (m_batch) {
    case 1: k_gemv_p12_h16_vec16<1><<<grid, block, 0, cu_stream>>>(sm, ex, lut, rowptr, ecol, eval, bias, x, y, d->n, d->k, has_esc); break;
    case 2: k_gemv_p12_h16_vec16<2><<<grid, block, 0, cu_stream>>>(sm, ex, lut, rowptr, ecol, eval, bias, x, y, d->n, d->k, has_esc); break;
    case 3: k_gemv_p12_h16_vec16<3><<<grid, block, 0, cu_stream>>>(sm, ex, lut, rowptr, ecol, eval, bias, x, y, d->n, d->k, has_esc); break;
    case 4: k_gemv_p12_h16_vec16<4><<<grid, block, 0, cu_stream>>>(sm, ex, lut, rowptr, ecol, eval, bias, x, y, d->n, d->k, has_esc); break;
    case 5: k_gemv_p12_h16_vec16<5><<<grid, block, 0, cu_stream>>>(sm, ex, lut, rowptr, ecol, eval, bias, x, y, d->n, d->k, has_esc); break;
    case 6: k_gemv_p12_h16_vec16<6><<<grid, block, 0, cu_stream>>>(sm, ex, lut, rowptr, ecol, eval, bias, x, y, d->n, d->k, has_esc); break;
    case 7: k_gemv_p12_h16_vec16<7><<<grid, block, 0, cu_stream>>>(sm, ex, lut, rowptr, ecol, eval, bias, x, y, d->n, d->k, has_esc); break;
    default: k_gemv_p12_h16_vec16<8><<<grid, block, 0, cu_stream>>>(sm, ex, lut, rowptr, ecol, eval, bias, x, y, d->n, d->k, has_esc); break;
  }
  return false;
}


template <int PushWorld>
__global__ __launch_bounds__(256, 4) void p12_direct_push_post_fp16_kernel(
    const uint4* __restrict__ src_u4,
    uint4* s0_0, uint4* s0_1, uint4* s0_2,
    uint4* s1_0, uint4* s1_1, uint4* s1_2,
    const uint32_t* push_gen,
    size_t total_u4) {
  const uint32_t slot = (onecat::sm70::nvfp4_detail::dp_ld_cv_u32(push_gen) + 1u) & 1u;
  uint4* const tx0 = (slot == 0u) ? s0_0 : s1_0;
  uint4* const tx1 = (PushWorld == 4) ? ((slot == 0u) ? s0_1 : s1_1) : nullptr;
  uint4* const tx2 = (PushWorld == 4) ? ((slot == 0u) ? s0_2 : s1_2) : nullptr;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total_u4; idx += stride) {
    const uint4 esc = onecat::sm70::dense_detail::dp_escape_u4(__ldg(src_u4 + idx));
    onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx0 + idx, esc);
    if constexpr (PushWorld == 4) {
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx1 + idx, esc);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx2 + idx, esc);
    }
  }
}

static inline OnecatStatus maybe_launch_p12_direct_push(
    const OnecatGemmP12Desc* desc, cudaStream_t cu_stream) {
  if (desc->dp_push_gen == nullptr || (desc->dp_world_size != 2 && desc->dp_world_size != 4)) {
    return ONECAT_OK;
  }
  if ((desc->n & 7) != 0) return ONECAT_ERR_INVALID_ARG;
  const size_t total_u4 = (size_t)desc->m * (size_t)(desc->n >> 3);
  if (total_u4 == 0) return ONECAT_OK;
  const unsigned int blocks = (unsigned int)min((size_t)160, ceil_div(total_u4, (size_t)256));
  const auto* src_u4 = static_cast<const uint4*>(desc->output);
  auto* s0_0 = static_cast<uint4*>(desc->dp_slot0[0]);
  auto* s0_1 = static_cast<uint4*>(desc->dp_slot0[1]);
  auto* s0_2 = static_cast<uint4*>(desc->dp_slot0[2]);
  auto* s1_0 = static_cast<uint4*>(desc->dp_slot1[0]);
  auto* s1_1 = static_cast<uint4*>(desc->dp_slot1[1]);
  auto* s1_2 = static_cast<uint4*>(desc->dp_slot1[2]);
  const auto* pg = static_cast<const uint32_t*>(desc->dp_push_gen);
  if (desc->dp_world_size == 4) {
    p12_direct_push_post_fp16_kernel<4><<<blocks, 256, 0, cu_stream>>>(
        src_u4, s0_0, s0_1, s0_2, s1_0, s1_1, s1_2, pg, total_u4);
  } else {
    p12_direct_push_post_fp16_kernel<2><<<blocks, 256, 0, cu_stream>>>(
        src_u4, s0_0, s0_1, s0_2, s1_0, s1_1, s1_2, pg, total_u4);
  }
  return check_kernel_launch("onecat_gemm_p12:direct_push");
}


// Fused P12 HMMA884 QKVG 4-way split epilogue (2 <= M <= 8, d0..d3 % 8 == 0, K % 128 == 0).
template <bool kHasEscapes>
__global__ void __launch_bounds__(128, 8)
k_p12_hmma_bk128_n8_m8_split4(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ out0,
    __half* __restrict__ out1,
    __half* __restrict__ out2,
    __half* __restrict__ out3,
    int d0, int d1, int d2, int d3,
    int m, int k) {
  __shared__ __align__(16) uint4 smem_u4[512];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int n_steps = k >> 7;
  const P12Lut4 lut = p12_load_lut4(exp_lut);

  const int b_r = tid >> 4;
  const int b_u4 = tid & 15;
  const int b_c8 = b_u4 << 3;
  const int b_swz = ((b_r & 3) << 1) | (b_r >> 2);
  const int wr_idx = (b_r << 4) | (b_u4 ^ b_swz);

  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int r_swz = ((r & 3) << 1) | (r >> 2);
  const int kw_u4 = (warp << 2) | q_split;
  const int rd_idx = (r << 4) | (kw_u4 ^ r_swz);

  const int row = tile * 8 + b_r;
  const uint8_t* sm_r = sm + static_cast<size_t>(row) * k;
  const uint8_t* ex_r = ex + static_cast<size_t>(row) * (k >> 1);
  const __half* a_ptr =
      (b_r < m) ? (a + static_cast<size_t>(b_r) * k + b_c8) : nullptr;

  if (a_ptr == nullptr) {
    smem_u4[256 + wr_idx] = make_uint4(0u, 0u, 0u, 0u);
    smem_u4[384 + wr_idx] = make_uint4(0u, 0u, 0u, 0u);
  }
  size_t k_off = static_cast<size_t>(b_c8);
  if (n_steps > 0) {
    smem_u4[wr_idx] = p12_load8_h16(sm_r, ex_r, k_off, lut);
    if (a_ptr != nullptr) {
      smem_u4[256 + wr_idx] = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
  }
  __syncthreads();

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
  int sb_cur = 0, sa_cur = 256;

  for (int st = 1; st < n_steps; ++st) {
    k_off += 128u;
    const uint4 nb = p12_load8_h16(sm_r, ex_r, k_off, lut);
    uint4 na = make_uint4(0u, 0u, 0u, 0u);
    if (a_ptr != nullptr) {
      a_ptr += 128;
      na = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, sb_cur, sa_cur, rd_idx, rd_idx, c0, c1, c2, c3, c4, c5, c6, c7);
    const int sb_nxt = sb_cur ^ 128;
    const int sa_nxt = sa_cur ^ 128;
    smem_u4[sb_nxt + wr_idx] = nb;
    if (a_ptr != nullptr) smem_u4[sa_nxt + wr_idx] = na;
    __syncthreads();
    sb_cur = sb_nxt;
    sa_cur = sa_nxt;
  }
  if (n_steps > 0) {
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, sb_cur, sa_cur, rd_idx, rd_idx, c0, c1, c2, c3, c4, c5, c6, c7);
  }

  auto red4 = [](float v) -> float {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
  };
  c0 = red4(c0); c1 = red4(c1); c2 = red4(c2); c3 = red4(c3);
  c4 = red4(c4); c5 = red4(c5); c6 = red4(c6); c7 = red4(c7);

  __syncthreads();
  auto sred = reinterpret_cast<float (*)[8][8]>(smem_u4);
  if (q_split == 0) {
    const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int r_o = r_e | 2;
    const int col0 = lane & 2;
    sred[warp][r_e][col0 + 0] = c0; sred[warp][r_e][col0 + 1] = c1;
    sred[warp][r_o][col0 + 0] = c2; sred[warp][r_o][col0 + 1] = c3;
    sred[warp][r_e][col0 + 4] = c4; sred[warp][r_e][col0 + 5] = c5;
    sred[warp][r_o][col0 + 4] = c6; sred[warp][r_o][col0 + 5] = c7;
  }
  __syncthreads();

  // Uniform per-CTA destination selection (all d0..d3 are multiples of 8).
  const int tile_col = tile * 8;
  __half* dst = nullptr;
  int dst_ld = 0;
  int dst_col0 = 0;
  if (tile_col < d0) {
    dst = out0; dst_ld = d0; dst_col0 = tile_col;
  } else if (tile_col < d0 + d1) {
    dst = out1; dst_ld = d1; dst_col0 = tile_col - d0;
  } else if (tile_col < d0 + d1 + d2) {
    dst = out2; dst_ld = d2; dst_col0 = tile_col - d0 - d1;
  } else {
    dst = out3; dst_ld = d3; dst_col0 = tile_col - d0 - d1 - d2;
  }

  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const int out_col = tile_col + cc;
    float sum = (sred[0][rr][cc] + sred[1][rr][cc]) +
                (sred[2][rr][cc] + sred[3][rr][cc]);
    if constexpr (kHasEscapes) {
      const int p0 = __ldg(rowptr + out_col);
      const int p1 = __ldg(rowptr + out_col + 1);
      const __half* a_row = a + static_cast<size_t>(rr) * k;
      for (int p = p0; p < p1; ++p) {
        sum = fmaf(__ldg(eval + p), __half2float(__ldg(a_row + __ldg(ecol + p))), sum);
      }
    }
    if (bias != nullptr) sum += __half2float(__ldg(bias + out_col));
    dst[static_cast<size_t>(rr) * dst_ld + dst_col0 + cc] = __float2half_rn(sum);
  }
}

// Fused P12 HMMA884 Gate+Up SwiGLU kernel (2 <= M <= 8, inter_local % 8 == 0, K % 128 == 0).
// Shares activation A load across gate [0..inter) and up [inter..2*inter), computes silu(gate)*up
// in-register, and writes directly to out_mid [M, inter_local]. 12 KiB SMEM, 6-8 CTAs/SM, lmem=0.
template <bool kHasEscapes, bool kGeGlu = false>
__global__ void __launch_bounds__(128, 6)
k_p12_hmma_bk128_n8_m8_swiglu(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ out_mid,
    int m, int inter_local, int k) {
  // 12,288 B (768 uint4): [0..127] sg0, [128..255] sg1, [256..383] su0, [384..511] su1,
  //                       [512..639] sa0, [640..767] sa1.
  __shared__ __align__(16) uint4 smem_u4[768];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int n_steps = k >> 7;
  const P12Lut4 lut = p12_load_lut4(exp_lut);

  const int b_r = tid >> 4;
  const int b_u4 = tid & 15;
  const int b_c8 = b_u4 << 3;
  const int b_swz = ((b_r & 3) << 1) | (b_r >> 2);
  const int wr_idx = (b_r << 4) | (b_u4 ^ b_swz);

  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int r_swz = ((r & 3) << 1) | (r >> 2);
  const int kw_u4 = (warp << 2) | q_split;
  const int rd_idx = (r << 4) | (kw_u4 ^ r_swz);

  const int row_g = tile * 8 + b_r;
  const int row_u = inter_local + row_g;
  const uint8_t* sm_g = sm + static_cast<size_t>(row_g) * k;
  const uint8_t* ex_g = ex + static_cast<size_t>(row_g) * (k >> 1);
  const uint8_t* sm_u = sm + static_cast<size_t>(row_u) * k;
  const uint8_t* ex_u = ex + static_cast<size_t>(row_u) * (k >> 1);
  const __half* a_ptr =
      (b_r < m) ? (a + static_cast<size_t>(b_r) * k + b_c8) : nullptr;

  if (a_ptr == nullptr) {
    smem_u4[512 + wr_idx] = make_uint4(0u, 0u, 0u, 0u);
    smem_u4[640 + wr_idx] = make_uint4(0u, 0u, 0u, 0u);
  }
  size_t k_off = static_cast<size_t>(b_c8);
  if (n_steps > 0) {
    smem_u4[0 + wr_idx] = p12_load8_h16(sm_g, ex_g, k_off, lut);
    smem_u4[256 + wr_idx] = p12_load8_h16(sm_u, ex_u, k_off, lut);
    if (a_ptr != nullptr) {
      smem_u4[512 + wr_idx] = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
  }
  __syncthreads();

  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
  int sg_cur = 0, su_cur = 256, sa_cur = 512;

  for (int st = 1; st < n_steps; ++st) {
    k_off += 128u;
    const uint4 ng = p12_load8_h16(sm_g, ex_g, k_off, lut);
    const uint4 nu = p12_load8_h16(sm_u, ex_u, k_off, lut);
    uint4 na = make_uint4(0u, 0u, 0u, 0u);
    if (a_ptr != nullptr) {
      a_ptr += 128;
      na = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, sg_cur, sa_cur, rd_idx, rd_idx, g0, g1, g2, g3, g4, g5, g6, g7);
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, su_cur, sa_cur, rd_idx, rd_idx, u0, u1, u2, u3, u4, u5, u6, u7);
    const int sg_nxt = sg_cur ^ 128;
    const int su_nxt = su_cur ^ 128;
    const int sa_nxt = sa_cur ^ 128;
    smem_u4[sg_nxt + wr_idx] = ng;
    smem_u4[su_nxt + wr_idx] = nu;
    if (a_ptr != nullptr) smem_u4[sa_nxt + wr_idx] = na;
    __syncthreads();
    sg_cur = sg_nxt;
    su_cur = su_nxt;
    sa_cur = sa_nxt;
  }
  if (n_steps > 0) {
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, sg_cur, sa_cur, rd_idx, rd_idx, g0, g1, g2, g3, g4, g5, g6, g7);
    onecat::sm70::fp16_detail::hmma_k8_smem_step(
        smem_u4, su_cur, sa_cur, rd_idx, rd_idx, u0, u1, u2, u3, u4, u5, u6, u7);
  }

  auto red4 = [](float v) -> float {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
  };
  g0 = red4(g0); g1 = red4(g1); g2 = red4(g2); g3 = red4(g3);
  g4 = red4(g4); g5 = red4(g5); g6 = red4(g6); g7 = red4(g7);
  u0 = red4(u0); u1 = red4(u1); u2 = red4(u2); u3 = red4(u3);
  u4 = red4(u4); u5 = red4(u5); u6 = red4(u6); u7 = red4(u7);

  __syncthreads();
  auto sred_g = reinterpret_cast<float (*)[8][8]>(smem_u4);
  auto sred_u = reinterpret_cast<float (*)[8][8]>(smem_u4 + 64);
  if (q_split == 0) {
    const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int r_o = r_e | 2;
    const int col0 = lane & 2;
    sred_g[warp][r_e][col0 + 0] = g0; sred_g[warp][r_e][col0 + 1] = g1;
    sred_g[warp][r_o][col0 + 0] = g2; sred_g[warp][r_o][col0 + 1] = g3;
    sred_g[warp][r_e][col0 + 4] = g4; sred_g[warp][r_e][col0 + 5] = g5;
    sred_g[warp][r_o][col0 + 4] = g6; sred_g[warp][r_o][col0 + 5] = g7;

    sred_u[warp][r_e][col0 + 0] = u0; sred_u[warp][r_e][col0 + 1] = u1;
    sred_u[warp][r_o][col0 + 0] = u2; sred_u[warp][r_o][col0 + 1] = u3;
    sred_u[warp][r_e][col0 + 4] = u4; sred_u[warp][r_e][col0 + 5] = u5;
    sred_u[warp][r_o][col0 + 4] = u6; sred_u[warp][r_o][col0 + 5] = u7;
  }
  __syncthreads();

  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const int out_col = tile * 8 + cc;
    const int up_col = inter_local + out_col;
    float gv = (sred_g[0][rr][cc] + sred_g[1][rr][cc]) +
               (sred_g[2][rr][cc] + sred_g[3][rr][cc]);
    float uv = (sred_u[0][rr][cc] + sred_u[1][rr][cc]) +
               (sred_u[2][rr][cc] + sred_u[3][rr][cc]);
    if constexpr (kHasEscapes) {
      const __half* a_row = a + static_cast<size_t>(rr) * k;
      for (int p = __ldg(rowptr + out_col), p1 = __ldg(rowptr + out_col + 1); p < p1; ++p) {
        gv = fmaf(__ldg(eval + p), __half2float(__ldg(a_row + __ldg(ecol + p))), gv);
      }
      for (int p = __ldg(rowptr + up_col), p1 = __ldg(rowptr + up_col + 1); p < p1; ++p) {
        uv = fmaf(__ldg(eval + p), __half2float(__ldg(a_row + __ldg(ecol + p))), uv);
      }
    }
    if (bias != nullptr) {
      gv += __half2float(__ldg(bias + out_col));
      uv += __half2float(__ldg(bias + up_col));
    }
    const float act_g = kGeGlu
        ? (0.5f * gv * (1.0f + tanhf(0.7978845608028654f * gv * (1.0f + 0.044715f * gv * gv))))
        : (gv / (1.0f + __expf(-gv)));
    out_mid[static_cast<size_t>(rr) * inter_local + out_col] = __float2half_rn(act_g * uv);
  }
}

}  // namespace


extern "C" OnecatStatus onecat_gemm_p12(OnecatSession sess,
                                        const OnecatGemmP12Desc* desc,
                                        OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->input == nullptr ||
      desc->sm == nullptr || desc->ex == nullptr || desc->exp_lut == nullptr ||
      desc->output == nullptr || desc->m < 0 || desc->n <= 0 || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  if ((desc->k & 15) != 0) return ONECAT_ERR_UNSUPPORTED;
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_p12");
  }

  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* x_base = static_cast<const __half*>(desc->input);
  auto* y_base = static_cast<__half*>(desc->output);

  // Decode fast path (M <= 12): direct in-register P12 GEMV, zero workspace.
  if (desc->m <= 12) {
    bool did_fused_dp = false;
    const bool single_shot = (desc->m <= 8);
    int rem = desc->m;
    int m_off = 0;
    while (rem > 0) {
      int step = (rem >= 8) ? 8 : rem;
      did_fused_dp = launch_gemv_batch(
          desc,
          x_base + (size_t)m_off * desc->k,
          y_base + (size_t)m_off * desc->n,
          step,
          single_shot,
          cu_stream);
      m_off += step;
      rem -= step;
    }
    OnecatStatus st = check_kernel_launch("onecat_gemm_p12:gemv");
    if (st != ONECAT_OK) return st;
    if (did_fused_dp) return ONECAT_OK;
    return maybe_launch_p12_direct_push(desc, cu_stream);
  }

  // Medium-batch fast path (13 <= M <= 256): in-kernel P12 SMEM-staged HMMA884
  // (zero FP16 weight workspace round-trip, FP32 acc, optional CSR escape epilogue).
  if (desc->m <= 256 && (desc->n & 31) == 0 && (desc->k & 63) == 0 &&
      desc->bias == nullptr) {
    using onecat::sm70::dense_detail::MultiOutPod;
    using onecat::sm70::dense_detail::MultiWeightPod;
    using onecat::sm70::dense_detail::P12Tag;
    using onecat::sm70::dense_detail::launch_dense_tiled_hmma_typed;
    using onecat::sm70::nvfp4_detail::DirectPushMailbox;

    MultiWeightPod mw{};
    mw.codes[0] = desc->sm;
    mw.scales[0] = desc->ex;
    mw.zeros[0] = desc->exp_lut;
    mw.global_scales[0] = 1.0f;
    mw.w_n[0] = desc->n;
    mw.w_end[0] = desc->n;
    mw.num_weights = 1;
    mw.total_n = desc->n;

    MultiOutPod mo{};
    mo.outs[0] = y_base;
    mo.out_n[0] = desc->n;
    mo.out_end[0] = desc->n;
    mo.num_outs = 1;

    const bool has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr);
    DirectPushMailbox mb{};
    int32_t push_world = 0;
    if (!has_esc && desc->dp_push_gen != nullptr &&
        (desc->dp_world_size == 2 || desc->dp_world_size == 4)) {
      mb.slot0[0] = static_cast<uint4*>(desc->dp_slot0[0]);
      mb.slot0[1] = static_cast<uint4*>(desc->dp_slot0[1]);
      mb.slot0[2] = static_cast<uint4*>(desc->dp_slot0[2]);
      mb.slot1[0] = static_cast<uint4*>(desc->dp_slot1[0]);
      mb.slot1[1] = static_cast<uint4*>(desc->dp_slot1[1]);
      mb.slot1[2] = static_cast<uint4*>(desc->dp_slot1[2]);
      mb.push_gen = static_cast<const uint32_t*>(desc->dp_push_gen);
      push_world = desc->dp_world_size;
    }

    OnecatStatus tst = launch_dense_tiled_hmma_typed<P12Tag>(
        x_base, mw, mo, nullptr, desc->workspace, desc->workspace_bytes,
        mb, push_world, false, desc->m, desc->n, desc->k, cu_stream);
    if (tst != ONECAT_OK) return tst;
    if (has_esc) {
      k_esc_p12_gemm_add<<<ceil_div(desc->n, 256), 256, 0, cu_stream>>>(
          static_cast<const int32_t*>(desc->rowptr),
          static_cast<const int32_t*>(desc->ecol),
          static_cast<const float*>(desc->eval),
          x_base, y_base, desc->m, desc->n, desc->k);
      OnecatStatus est = check_kernel_launch("onecat_gemm_p12:tiled_esc");
      if (est != ONECAT_OK) return est;
    }
    if (push_world > 0) return ONECAT_OK;
    return maybe_launch_p12_direct_push(desc, cu_stream);
  }

  // Prefill path (M > 12): unpack rows into workspace FP16 + cuBLASLt FP16 GEMM (FP32 acc).
  const size_t row_bytes = (size_t)desc->k * sizeof(__half);
  if (desc->workspace == nullptr || desc->workspace_bytes < row_bytes) {
    // Fallback to chunked GEMV if no workspace was provided.
    int rem = desc->m;
    int m_off = 0;
    while (rem > 0) {
      int step = (rem >= 8) ? 8 : rem;
      launch_gemv_batch(
          desc,
          x_base + (size_t)m_off * desc->k,
          y_base + (size_t)m_off * desc->n,
          step,
          false,
          cu_stream);
      m_off += step;
      rem -= step;
    }
    return check_kernel_launch("onecat_gemm_p12:gemv_fallback");
  }

  int max_rows = (int)min((size_t)desc->n, desc->workspace_bytes / row_bytes);
  if (max_rows >= 8) {
    max_rows &= ~7;  // keep tile N multiple of 8 for SM70 Tensor Cores
  }
  auto* ws_fp16 = static_cast<__half*>(desc->workspace);
  const auto* sm_base = static_cast<const uint8_t*>(desc->sm);
  const auto* ex_base = static_cast<const uint8_t*>(desc->ex);
  const auto* lut = static_cast<const uint8_t*>(desc->exp_lut);
  const auto* rowptr = static_cast<const int32_t*>(desc->rowptr);
  const auto* ecol = static_cast<const int32_t*>(desc->ecol);
  const auto* eval = static_cast<const float*>(desc->eval);
  const auto* bias_h = static_cast<const __half*>(desc->bias);
  const bool tiled = (max_rows < desc->n);
  cublasHandle_t cublas = nullptr;
  if (tiled) {
    cublas = onecat::detail::unwrap_cublas(sess);
    OnecatStatus st = onecat::sm70::check_cublas(
        cublasSetStream(cublas, cu_stream), "onecat_gemm_p12 cublasSetStream");
    if (st != ONECAT_OK) return st;
  }

  for (int r0 = 0; r0 < desc->n; r0 += max_rows) {
    const int rn = min(max_rows, desc->n - r0);
    const size_t n8 = ((size_t)rn * (size_t)desc->k) >> 3;
    k_unpack_p12_h16_vec8<<<(unsigned int)ceil_div(n8, (size_t)256), 256, 0, cu_stream>>>(
        sm_base + (size_t)r0 * desc->k,
        ex_base + (size_t)r0 * (desc->k >> 1),
        lut,
        ws_fp16,
        n8);
    if (desc->num_escapes > 0 && rowptr != nullptr) {
      k_esc_p12_h16_range<<<ceil_div(rn, 256), 256, 0, cu_stream>>>(
          rowptr, ecol, eval, ws_fp16, r0, rn, desc->k);
    }
    OnecatStatus st = check_kernel_launch("onecat_gemm_p12:unpack");
    if (st != ONECAT_OK) return st;

    // Full-N path: single cuBLASLt HMMA884 GEMM via onecat_gemm_fp16.
    if (!tiled) {
      OnecatGemmFp16Desc gdesc{};
      gdesc.a = desc->input;
      gdesc.b = ws_fp16;
      gdesc.bias = desc->bias;
      gdesc.c = desc->output;
      gdesc.m = desc->m;
      gdesc.n = desc->n;
      gdesc.k = desc->k;
      gdesc.alpha = 1.0f;
      gdesc.beta = 0.0f;
      gdesc.out_fp32 = false;
      gdesc.accumulate_fp32 = true;
      OnecatStatus gst = onecat_gemm_fp16(sess, &gdesc, stream);
      if (gst != ONECAT_OK) return gst;
      return maybe_launch_p12_direct_push(desc, cu_stream);
    }

    // Row-tiled TensorCore GEMM: writes directly to C[:, r0:r0+rn] with ldc = desc->n.
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t cb_st = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        rn, desc->m, desc->k,
        &alpha,
        ws_fp16, CUDA_R_16F, desc->k,
        desc->input, CUDA_R_16F, desc->k,
        &beta,
        y_base + r0, CUDA_R_16F, desc->n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cb_st == CUBLAS_STATUS_NOT_SUPPORTED) {
      cb_st = cublasGemmEx(
          cublas, CUBLAS_OP_T, CUBLAS_OP_N,
          rn, desc->m, desc->k,
          &alpha,
          ws_fp16, CUDA_R_16F, desc->k,
          desc->input, CUDA_R_16F, desc->k,
          &beta,
          y_base + r0, CUDA_R_16F, desc->n,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    st = onecat::sm70::check_cublas(cb_st, "onecat_gemm_p12:tiled_gemm");
    if (st != ONECAT_OK) return st;

    if (bias_h != nullptr) {
      const size_t total = (size_t)desc->m * (size_t)rn;
      k_add_bias_tile_h16<<<(unsigned int)ceil_div(total, (size_t)256), 256, 0, cu_stream>>>(
          y_base, bias_h, desc->m, desc->n, r0, rn);
      st = check_kernel_launch("onecat_gemm_p12:tiled_bias");
      if (st != ONECAT_OK) return st;
    }
  }
  return maybe_launch_p12_direct_push(desc, cu_stream);
}


extern "C" OnecatStatus onecat_gemm_p12_split4(
    OnecatSession sess,
    const OnecatGemmP12Desc* desc,
    void* out0, void* out1, void* out2, void* out3,
    int32_t d0, int32_t d1, int32_t d2, int32_t d3,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->input == nullptr ||
      desc->sm == nullptr || desc->ex == nullptr || desc->exp_lut == nullptr ||
      out0 == nullptr || out1 == nullptr || out2 == nullptr || out3 == nullptr) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 2 || desc->m > 8 || (desc->k & 127) != 0 ||
      (d0 & 7) != 0 || (d1 & 7) != 0 || (d2 & 7) != 0 || (d3 & 7) != 0 ||
      (d0 + d1 + d2 + d3) != desc->n) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_p12_split4");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr);
  if (has_esc) {
    k_p12_hmma_bk128_n8_m8_split4<true><<<desc->n / 8, 128, 0, cu_stream>>>(
        static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
        static_cast<const uint8_t*>(desc->exp_lut), static_cast<const int32_t*>(desc->rowptr),
        static_cast<const int32_t*>(desc->ecol), static_cast<const float*>(desc->eval),
        static_cast<const __half*>(desc->bias), static_cast<const __half*>(desc->input),
        static_cast<__half*>(out0), static_cast<__half*>(out1),
        static_cast<__half*>(out2), static_cast<__half*>(out3),
        d0, d1, d2, d3, desc->m, desc->k);
  } else {
    k_p12_hmma_bk128_n8_m8_split4<false><<<desc->n / 8, 128, 0, cu_stream>>>(
        static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
        static_cast<const uint8_t*>(desc->exp_lut), nullptr, nullptr, nullptr,
        static_cast<const __half*>(desc->bias), static_cast<const __half*>(desc->input),
        static_cast<__half*>(out0), static_cast<__half*>(out1),
        static_cast<__half*>(out2), static_cast<__half*>(out3),
        d0, d1, d2, d3, desc->m, desc->k);
  }
  return check_kernel_launch("onecat_gemm_p12_split4");
}

extern "C" OnecatStatus onecat_gemm_p12_swiglu(
    OnecatSession sess,
    const OnecatGemmP12Desc* desc,
    void* out_mid,
    int32_t inter_local,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->input == nullptr ||
      desc->sm == nullptr || desc->ex == nullptr || desc->exp_lut == nullptr ||
      out_mid == nullptr) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 2 || desc->m > 8 || (desc->k & 127) != 0 ||
      inter_local <= 0 || (inter_local & 7) != 0 || desc->n != 2 * inter_local) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_p12_swiglu");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr);
  if (has_esc) {
    k_p12_hmma_bk128_n8_m8_swiglu<true><<<inter_local / 8, 128, 0, cu_stream>>>(
        static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
        static_cast<const uint8_t*>(desc->exp_lut), static_cast<const int32_t*>(desc->rowptr),
        static_cast<const int32_t*>(desc->ecol), static_cast<const float*>(desc->eval),
        static_cast<const __half*>(desc->bias), static_cast<const __half*>(desc->input),
        static_cast<__half*>(out_mid), desc->m, inter_local, desc->k);
  } else {
    k_p12_hmma_bk128_n8_m8_swiglu<false><<<inter_local / 8, 128, 0, cu_stream>>>(
        static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
        static_cast<const uint8_t*>(desc->exp_lut), nullptr, nullptr, nullptr,
        static_cast<const __half*>(desc->bias), static_cast<const __half*>(desc->input),
        static_cast<__half*>(out_mid), desc->m, inter_local, desc->k);
  }
  return check_kernel_launch("onecat_gemm_p12_swiglu");
}

extern "C" OnecatStatus onecat_gemm_p12_geglu(
    OnecatSession sess,
    const OnecatGemmP12Desc* desc,
    void* out_mid,
    int32_t inter_local,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->input == nullptr ||
      desc->sm == nullptr || desc->ex == nullptr || desc->exp_lut == nullptr ||
      out_mid == nullptr) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 2 || desc->m > 8 || (desc->k & 127) != 0 ||
      inter_local <= 0 || (inter_local & 7) != 0 || desc->n != 2 * inter_local) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_p12_geglu");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr);
  if (has_esc) {
    k_p12_hmma_bk128_n8_m8_swiglu<true, true><<<inter_local / 8, 128, 0, cu_stream>>>(
        static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
        static_cast<const uint8_t*>(desc->exp_lut), static_cast<const int32_t*>(desc->rowptr),
        static_cast<const int32_t*>(desc->ecol), static_cast<const float*>(desc->eval),
        static_cast<const __half*>(desc->bias), static_cast<const __half*>(desc->input),
        static_cast<__half*>(out_mid), desc->m, inter_local, desc->k);
  } else {
    k_p12_hmma_bk128_n8_m8_swiglu<false, true><<<inter_local / 8, 128, 0, cu_stream>>>(
        static_cast<const uint8_t*>(desc->sm), static_cast<const uint8_t*>(desc->ex),
        static_cast<const uint8_t*>(desc->exp_lut), nullptr, nullptr, nullptr,
        static_cast<const __half*>(desc->bias), static_cast<const __half*>(desc->input),
        static_cast<__half*>(out_mid), desc->m, inter_local, desc->k);
  }
  return check_kernel_launch("onecat_gemm_p12_geglu");
}


__global__ void k_p12_scale_expert_weights(
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale,
    float* __restrict__ out_weights,
    int32_t count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    int e = expert_ids[i];
    out_weights[i] = expert_weights[i] * per_expert_scale[e];
  }
}

extern "C" void onecat_p12_scale_expert_weights(
    const int32_t* expert_ids,
    const float* expert_weights,
    const float* per_expert_scale,
    float* out_weights,
    int32_t count,
    cudaStream_t stream) {
  if (count <= 0) return;
  int blocks = (count + 255) / 256;
  k_p12_scale_expert_weights<<<blocks, 256, 0, stream>>>(
      expert_ids, expert_weights, per_expert_scale, out_weights, count);
}
