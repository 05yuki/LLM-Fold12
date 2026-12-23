// SPDX-License-Identifier: Apache-2.0
// Vectorized p12_v2.cu: 4-wide PRMT P12 LUT decode, chunked HFMA2 batched GEMV, and 128-bit coalesced loads.
#include "p12_common.cuh"
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ float reduce_block(float acc, float* sh) {
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if (lane == 0) sh[w] = acc;
  __syncthreads();
  float t = 0.f;
  if (threadIdx.x == 0) {
    int nw = blockDim.x >> 5;
    for (int i = 0; i < nw; i++) t += sh[i];
  }
  return t;
}

__device__ __forceinline__ uint16_t decode_p12_u16_scalar(uint32_t b, uint32_t code, P12Lut4 lut) {
  uint32_t w = (code < 4u) ? lut.w0 : ((code < 8u) ? lut.w1 : ((code < 12u) ? lut.w2 : lut.w3));
  uint32_t e = (w >> ((code & 3u) << 3)) & 0xFFu;
  uint32_t bits = ((b & 0x80u) << 8) | (e << 7) | (b & 0x7Fu);
  return code == 15u ? (uint16_t)0 : (uint16_t)bits;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
  return __uint_as_float((uint32_t)u << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

__global__ void k_gemv_p12(const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
                           const int* __restrict__ rowptr, const int* __restrict__ ecol,
                           const float* __restrict__ eval, const float* __restrict__ x,
                           float* __restrict__ y, int cols, P12Lut4 lut) {
  __shared__ float sh[32];
  int r = blockIdx.x;
  const uint32_t* a = (const uint32_t*)(sm + (size_t)r * cols);
  const uint16_t* e = (const uint16_t*)(ex + (size_t)r * (cols >> 1));
  const float4* x4 = (const float4*)x;
  float acc = 0.f;
  for (int q = threadIdx.x; q < (cols >> 2); q += blockDim.x) {
    uint32_t v = __ldg(a + q);
    uint32_t c = __ldg(e + q);
    float4 xv = __ldg(x4 + q);
    float w0, w1, w2, w3;
    p12_decode4_f32(v, c, lut, w0, w1, w2, w3);
    acc = fmaf(w0, xv.x, acc);
    acc = fmaf(w1, xv.y, acc);
    acc = fmaf(w2, xv.z, acc);
    acc = fmaf(w3, xv.w, acc);
  }
  float t = reduce_block(acc, sh);
  if (threadIdx.x == 0) {
    if (rowptr != nullptr) {
      for (int i = rowptr[r]; i < rowptr[r + 1]; i++) t = fmaf(eval[i], x[ecol[i]], t);
    }
    y[r] = t;
  }
}

__global__ void __launch_bounds__(256, 4) k_unpack_h16_vec16(const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
                                   __half* __restrict__ out, size_t n16, P12Lut4 lut) {
  size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= n16) return;
  uint4 v4 = p12_ld_stream_u4(((const uint4*)sm) + q);
  uint2 c2 = p12_ld_stream_u2(((const uint2*)ex) + q);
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

__global__ void __launch_bounds__(256, 4) k_unpack_h16(const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
                             __half* __restrict__ out, size_t n4, P12Lut4 lut) {
  size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= n4) return;
  uint32_t v = ((const uint32_t*)sm)[q];
  uint32_t c = ((const uint16_t*)ex)[q];
  __half2 h0, h1;
  p12_decode4_h2(v, c, lut, h0, h1);
  ((uint2*)out)[q] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
}

__device__ __forceinline__ bool p12_fits_h16_normal(float v) {
  uint32_t u = __float_as_uint(v);
  if ((u & 0x7FFFFFFFu) == 0u) return true;
  int e = (int)((u >> 23) & 0xFFu);
  return (e >= 110 && e <= 142);
}

__global__ void __launch_bounds__(256, 4) k_esc_h16(const int* __restrict__ rowptr, const int* __restrict__ ecol,
                          const float* __restrict__ eval, __half* __restrict__ out, int rows, int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int s0 = __ldg(rowptr + r), s1 = __ldg(rowptr + r + 1);
  if (s0 >= s1) return;
  p12_pdl_wait();
  for (int i = s0; i < s1; i++) {
    float v = __ldg(eval + i);
    if (p12_fits_h16_normal(v)) {
      out[(size_t)r * cols + __ldg(ecol + i)] = __float2half(v);
    }
  }
}

__global__ void __launch_bounds__(256, 4) k_esc_h16_scaled(
    const int* __restrict__ rowptr, const int* __restrict__ ecol,
    const float* __restrict__ eval, __half* __restrict__ out,
    int rows, int cols, float esc_scale) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int s0 = __ldg(rowptr + r), s1 = __ldg(rowptr + r + 1);
  if (s0 >= s1) return;
  p12_pdl_wait();
  for (int i = s0; i < s1; i++) {
    float v = __ldg(eval + i) * esc_scale;
    if (p12_fits_h16_normal(v)) {
      out[(size_t)r * cols + __ldg(ecol + i)] = __float2half(v);
    }
  }
}

// Exact FP32 residual accumulation for CSR escapes excluded from FP16 unpack buffer.
// Coalesced r-inner, TILE_M=8 outer layout: adjacent threads process sorted OOB rows r
// so out[m * rows + r] is coalesced and x[m0..m0+7, :] stays L1-resident while CSR
// metadata loads are amortized 8x across tokens. Launched ONLY when n_oob_rows > 0.
__global__ void __launch_bounds__(256, 4) k_esc_oob_rows_h16(
    const int* __restrict__ oob_rows,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ x,
    __half* __restrict__ out,
    int M, int rows, int cols, float esc_scale, int n_oob_rows) {
  const int r_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (r_idx >= n_oob_rows) return;
  const int m0 = blockIdx.y << 3;
  if (m0 >= M) return;
  const int m_rem = M - m0;
  const int m_cnt = (m_rem < 8) ? m_rem : 8;
  const int r = __ldg(oob_rows + r_idx);
  const int s0 = __ldg(rowptr + r);
  const int s1 = __ldg(rowptr + r + 1);
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  bool any = false;
  for (int i = s0; i < s1; ++i) {
    const float v = __ldg(eval + i);
    if (!p12_fits_h16_normal(v * esc_scale)) {
      any = true;
      const int c = __ldg(ecol + i);
      const __half* xc = x + (size_t)m0 * cols + c;
      if (m_cnt == 8) {
#pragma unroll
        for (int tm = 0; tm < 8; ++tm) {
          acc[tm] = fmaf(v, __half2float(__ldg(xc + (size_t)tm * cols)), acc[tm]);
        }
      } else {
        for (int tm = 0; tm < m_cnt; ++tm) {
          acc[tm] = fmaf(v, __half2float(__ldg(xc + (size_t)tm * cols)), acc[tm]);
        }
      }
    }
  }
  if (!any) return;
  __half* orow = out + (size_t)m0 * rows + r;
  if (m_cnt == 8) {
#pragma unroll
    for (int tm = 0; tm < 8; ++tm) {
      if (acc[tm] != 0.0f) {
        const size_t off = (size_t)tm * rows;
        orow[off] = __float2half(__half2float(orow[off]) + acc[tm]);
      }
    }
  } else {
    for (int tm = 0; tm < m_cnt; ++tm) {
      if (acc[tm] != 0.0f) {
        const size_t off = (size_t)tm * rows;
        orow[off] = __float2half(__half2float(orow[off]) + acc[tm]);
      }
    }
  }
}

// Warp-per-row, 128-bit coalesced, direct FP16 I/O, batched M=1..16 GEMV.
// M<=8 (dispatches all M<=12 decode): 4-wide PRMT decode -> FP32 + FP32 FMA (0 FP16 weight rounding & 0 __hfma2 overflow).
// M==16: 4-wide PRMT decode -> __half2 + uint4 x loads + chunked __hfma2 flushed every 8 elems.
template <int M_BATCH>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 6 : (M_BATCH <= 8 ? 4 : 3)) k_gemv_p12_h16_vec16(
#else
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 8 : (M_BATCH <= 4 ? 6 : 4)) k_gemv_p12_h16_vec16(
#endif
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int rows,
    int cols,
    P12Lut4 lut
) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;

  const int n16 = cols >> 4;
  const int n8 = cols >> 3;
  const uint4* a16 = reinterpret_cast<const uint4*>(sm + (size_t)r * cols);
  const uint2* e16 = reinterpret_cast<const uint2*>(ex + (size_t)r * (cols >> 1));

  float acc[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.f;

  p12_pdl_wait();
  if constexpr (M_BATCH == 1) {
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    float a = 0.f;
    for (int q = lane; q < n16; q += 32) {
      const uint4 v4 = p12_ld_stream_u4(a16 + q);
      const uint2 c2 = p12_ld_stream_u2(e16 + q);
      const uint4 xv0 = p12_ld_ca_u4(x8 + (q << 1));
      const uint4 xv1 = p12_ld_ca_u4(x8 + (q << 1) + 1);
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
  } else if constexpr (M_BATCH <= 4) {
    const uint4* x8_base = reinterpret_cast<const uint4*>(x);
    for (int q = lane; q < n16; q += 32) {
      const uint4 v4 = p12_ld_stream_u4(a16 + q);
      const uint2 c2 = p12_ld_stream_u2(e16 + q);
      float w0, w1, w2, w3, w4, w5, w6, w7;

      p12_decode4_f32(v4.x, c2.x & 0xFFFFu, lut, w0, w1, w2, w3);
      p12_decode4_f32(v4.y, c2.x >> 16, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint4 xv = p12_ld_ca_u4(x8_base + (size_t)m * n8 + (q << 1));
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
        const uint4 xv = p12_ld_ca_u4(x8_base + (size_t)m * n8 + (q << 1) + 1);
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
  } else if constexpr (M_BATCH <= 8) {
    // M=5..8 (and M=9..12 via 8 + remainder): 4 weights at a time -> FP32 FMA (0 spills, exact BF16).
    const int n4 = cols >> 2;
    const uint2* x4_base = reinterpret_cast<const uint2*>(x);
    for (int q = lane; q < n16; q += 32) {
      const uint4 v4 = p12_ld_stream_u4(a16 + q);
      const uint2 c2 = p12_ld_stream_u2(e16 + q);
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
  } else {
    // M_BATCH = 8, 16: flush every 8 elements so zero hacc[] registers are held live (0 spills).
    const uint4* x8_base = reinterpret_cast<const uint4*>(x);
    for (int q = lane; q < n16; q += 32) {
      const uint4 v4 = p12_ld_stream_u4(a16 + q);
      const uint2 c2 = p12_ld_stream_u2(e16 + q);
      __half2 wh0, wh1, wh2, wh3;

      p12_decode4_h2(v4.x, c2.x & 0xFFFFu, lut, wh0, wh1);
      p12_decode4_h2(v4.y, c2.x >> 16, lut, wh2, wh3);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint4 xv = p12_ld_ca_u4(x8_base + (size_t)m * n8 + (q << 1));
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        __half2 ha = __hmul2(wh0, xh[0]);
        ha = __hfma2(wh1, xh[1], ha);
        ha = __hfma2(wh2, xh[2], ha);
        ha = __hfma2(wh3, xh[3], ha);
        const float2 fa = __half22float2(ha);
        acc[m] += fa.x + fa.y;
      }

      p12_decode4_h2(v4.z, c2.y & 0xFFFFu, lut, wh0, wh1);
      p12_decode4_h2(v4.w, c2.y >> 16, lut, wh2, wh3);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint4 xv = p12_ld_ca_u4(x8_base + (size_t)m * n8 + (q << 1) + 1);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        __half2 ha = __hmul2(wh0, xh[0]);
        ha = __hfma2(wh1, xh[1], ha);
        ha = __hfma2(wh2, xh[2], ha);
        ha = __hfma2(wh3, xh[3], ha);
        const float2 fa = __half22float2(ha);
        acc[m] += fa.x + fa.y;
      }
    }
  }

  if (rowptr != nullptr) {
    const int es = __ldg(rowptr + r), ee = __ldg(rowptr + r + 1);
    for (int i = es + lane; i < ee; i += 32) {
      const int c = __ldg(ecol + i);
      const float ev = __ldg(eval + i);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = fmaf(ev, __half2float(__ldg(x + (size_t)m * cols + c)), acc[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float t = acc[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      t += __shfl_down_sync(0xffffffffu, t, o);
    }
    if (lane == 0) {
      y[(size_t)m * rows + r] = __float2half(t);
    }
  }
}

template <int M_BATCH>
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 8 : (M_BATCH <= 4 ? 6 : 4)) k_gemv_p12_h16_vec4(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int rows,
    int cols,
    P12Lut4 lut
) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;

  const int n4 = cols >> 2;
  const uint32_t* a4 = reinterpret_cast<const uint32_t*>(sm + (size_t)r * cols);
  const uint16_t* e4 = reinterpret_cast<const uint16_t*>(ex + (size_t)r * (cols >> 1));

  float acc[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.f;

  for (int q = lane; q < n4; q += 32) {
    uint32_t v = __ldg(a4 + q);
    uint32_t c = __ldg(e4 + q);
    float w0, w1, w2, w3;
    p12_decode4_f32(v, c, lut, w0, w1, w2, w3);
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
      const uint2* xm = reinterpret_cast<const uint2*>(x + (size_t)m * cols);
      uint2 xv = __ldg(xm + q);
      float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
      float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
      float a = acc[m];
      a = fmaf(w0, f0.x, a);
      a = fmaf(w1, f0.y, a);
      a = fmaf(w2, f1.x, a);
      a = fmaf(w3, f1.y, a);
      acc[m] = a;
    }
  }

  if (rowptr != nullptr) {
    const int es = __ldg(rowptr + r), ee = __ldg(rowptr + r + 1);
    for (int i = es + lane; i < ee; i += 32) {
      const int c = __ldg(ecol + i);
      const float ev = __ldg(eval + i);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = fmaf(ev, __half2float(__ldg(x + (size_t)m * cols + c)), acc[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float t = acc[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      t += __shfl_down_sync(0xffffffffu, t, o);
    }
    if (lane == 0) {
      y[(size_t)m * rows + r] = __float2half(t);
    }
  }
}

// Half-warp (16 threads/row, 8 rows/block) M=1 GEMV for medium row counts (e.g. R=5376)
// where 1-warp/row leaves a tail wave on 80-SM V100.
__global__ void __launch_bounds__(128, 8) k_gemv_p12_h16_vec16_hw(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int rows,
    int cols,
    P12Lut4 lut
) {
  const int hw = threadIdx.x >> 4;
  const int lane = threadIdx.x & 15;
  const int r = (blockIdx.x << 3) + hw;
  if (r >= rows) return;

  const int n16 = cols >> 4;
  const uint4* a16 = reinterpret_cast<const uint4*>(sm + (size_t)r * cols);
  const uint2* e16 = reinterpret_cast<const uint2*>(ex + (size_t)r * (cols >> 1));
  const uint4* x8 = reinterpret_cast<const uint4*>(x);

  float acc = 0.f;
  p12_pdl_wait();
  for (int q = lane; q < n16; q += 16) {
    const uint4 v4 = p12_ld_stream_u4(a16 + q);
    const uint2 c2 = p12_ld_stream_u2(e16 + q);
    const uint4 xv0 = p12_ld_ca_u4(x8 + (q << 1));
    const uint4 xv1 = p12_ld_ca_u4(x8 + (q << 1) + 1);
    const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
    const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
    float w0, w1, w2, w3;
    float2 f0, f1;

    p12_decode4_f32(v4.x, c2.x & 0xFFFFu, lut, w0, w1, w2, w3);
    f0 = __half22float2(xh0[0]); f1 = __half22float2(xh0[1]);
    acc = fmaf(w0, f0.x, acc); acc = fmaf(w1, f0.y, acc); acc = fmaf(w2, f1.x, acc); acc = fmaf(w3, f1.y, acc);

    p12_decode4_f32(v4.y, c2.x >> 16, lut, w0, w1, w2, w3);
    f0 = __half22float2(xh0[2]); f1 = __half22float2(xh0[3]);
    acc = fmaf(w0, f0.x, acc); acc = fmaf(w1, f0.y, acc); acc = fmaf(w2, f1.x, acc); acc = fmaf(w3, f1.y, acc);

    p12_decode4_f32(v4.z, c2.y & 0xFFFFu, lut, w0, w1, w2, w3);
    f0 = __half22float2(xh1[0]); f1 = __half22float2(xh1[1]);
    acc = fmaf(w0, f0.x, acc); acc = fmaf(w1, f0.y, acc); acc = fmaf(w2, f1.x, acc); acc = fmaf(w3, f1.y, acc);

    p12_decode4_f32(v4.w, c2.y >> 16, lut, w0, w1, w2, w3);
    f0 = __half22float2(xh1[2]); f1 = __half22float2(xh1[3]);
    acc = fmaf(w0, f0.x, acc); acc = fmaf(w1, f0.y, acc); acc = fmaf(w2, f1.x, acc); acc = fmaf(w3, f1.y, acc);
  }
  if (rowptr != nullptr) {
    const int es = rowptr[r], ee = rowptr[r + 1];
    for (int i = es + lane; i < ee; i += 16) {
      acc = fmaf(eval[i], __half2float(x[ecol[i]]), acc);
    }
  }
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, o, 16);
  }
  if (lane == 0) {
    y[r] = __float2half(acc);
  }
}

// Fused M=1 gate_up_proj + GeGLU / SwiGLU: reads x ONCE for paired (gate[r], up[r]) rows,
// eliminates the intermediate [1, 2*H] buffer and separate activation kernel launches.
// act_type: 0 = gelu_pytorch_tanh (Gemma 4), 1 = silu (Qwen / Llama).
__global__ void __launch_bounds__(128, 6) k_gemv_p12_h16_act_hw(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int half_rows,
    int cols,
    P12Lut4 lut,
    int act_type
) {
  const int hw = threadIdx.x >> 4;
  const int lane = threadIdx.x & 15;
  const int r = (blockIdx.x << 3) + hw;
  if (r >= half_rows) return;
  const int r_up = r + half_rows;

  const int n16 = cols >> 4;
  const uint4* ag = reinterpret_cast<const uint4*>(sm + (size_t)r * cols);
  const uint2* eg = reinterpret_cast<const uint2*>(ex + (size_t)r * (cols >> 1));
  const uint4* au = reinterpret_cast<const uint4*>(sm + (size_t)r_up * cols);
  const uint2* eu = reinterpret_cast<const uint2*>(ex + (size_t)r_up * (cols >> 1));
  const uint4* x8 = reinterpret_cast<const uint4*>(x);

  float acc_g = 0.f, acc_u = 0.f;
  for (int q = lane; q < n16; q += 16) {
    const uint4 vg = p12_ld_stream_u4(ag + q);
    const uint2 cg = p12_ld_stream_u2(eg + q);
    const uint4 vu = p12_ld_stream_u4(au + q);
    const uint2 cu = p12_ld_stream_u2(eu + q);
    const uint4 xv0 = p12_ld_ca_u4(x8 + (q << 1));
    const uint4 xv1 = p12_ld_ca_u4(x8 + (q << 1) + 1);
    const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
    const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
    const uint32_t vgs[4] = {vg.x, vg.y, vg.z, vg.w};
    const uint32_t cgs[4] = {cg.x & 0xFFFFu, cg.x >> 16, cg.y & 0xFFFFu, cg.y >> 16};
    const uint32_t vus[4] = {vu.x, vu.y, vu.z, vu.w};
    const uint32_t cus[4] = {cu.x & 0xFFFFu, cu.x >> 16, cu.y & 0xFFFFu, cu.y >> 16};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f0 = __half22float2(j < 2 ? xh0[2 * j] : xh1[2 * (j - 2)]);
      const float2 f1 = __half22float2(j < 2 ? xh0[2 * j + 1] : xh1[2 * (j - 2) + 1]);
      float w0, w1, w2, w3;
      p12_decode4_f32(vgs[j], cgs[j], lut, w0, w1, w2, w3);
      acc_g = fmaf(w0, f0.x, acc_g); acc_g = fmaf(w1, f0.y, acc_g);
      acc_g = fmaf(w2, f1.x, acc_g); acc_g = fmaf(w3, f1.y, acc_g);
      p12_decode4_f32(vus[j], cus[j], lut, w0, w1, w2, w3);
      acc_u = fmaf(w0, f0.x, acc_u); acc_u = fmaf(w1, f0.y, acc_u);
      acc_u = fmaf(w2, f1.x, acc_u); acc_u = fmaf(w3, f1.y, acc_u);
    }
  }
  if (rowptr != nullptr) {
    const int esg = rowptr[r], eeg = rowptr[r + 1];
    for (int i = esg + lane; i < eeg; i += 16) {
      acc_g = fmaf(eval[i], __half2float(x[ecol[i]]), acc_g);
    }
    const int esu = rowptr[r_up], eeu = rowptr[r_up + 1];
    for (int i = esu + lane; i < eeu; i += 16) {
      acc_u = fmaf(eval[i], __half2float(x[ecol[i]]), acc_u);
    }
  }
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    acc_g += __shfl_down_sync(0xffffffffu, acc_g, o, 16);
    acc_u += __shfl_down_sync(0xffffffffu, acc_u, o, 16);
  }
  if (lane == 0) {
    float act;
    if (act_type == 0) {
      float g3 = acc_g * acc_g * acc_g;
      act = 0.5f * acc_g * (1.0f + tanhf(0.7978845608028654f * fmaf(0.044715f, g3, acc_g)));
    } else {
      act = acc_g / (1.0f + __expf(-acc_g));
    }
    y[r] = __float2half(act * acc_u);
  }
}

// Warp-per-row (32 threads/row, 4 rows/block) 128-bit coalesced M=1 FP16 GEMV (FP32 accumulate).
// Used for large tied FP16 lm_head (e.g. 65536x5376) where WMMA pads M=1 to M=8.
__global__ void __launch_bounds__(128, 8) k_gemv_f16_vec8(
    const __half* __restrict__ w,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int rows,
    int cols) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;
  const int n8 = cols >> 3;
  const uint4* w8 = reinterpret_cast<const uint4*>(w + (size_t)r * cols);
  const uint4* x8 = reinterpret_cast<const uint4*>(x);
  float acc = 0.0f;
  for (int q = lane; q < n8; q += 32) {
    uint4 wv = p12_ld_stream_u4(w8 + q);
    uint4 xv = p12_ld_ca_u4(x8 + q);
    const __half2* wh = reinterpret_cast<const __half2*>(&wv);
    const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 wf = __half22float2(wh[j]);
      float2 xf = __half22float2(xh[j]);
      acc = fmaf(wf.x, xf.x, acc);
      acc = fmaf(wf.y, xf.y, acc);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, o);
  }
  if (lane == 0) {
    y[r] = __float2half(acc);
  }
}

// 32-lane warp-per-pair variant of fused gate_up + GeGLU/SwiGLU (4 pairs/block).
__global__ void __launch_bounds__(128, 6) k_gemv_p12_h16_act_w(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int half_rows,
    int cols,
    P12Lut4 lut,
    int act_type
) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= half_rows) return;
  const int r_up = r + half_rows;

  const int n16 = cols >> 4;
  const uint4* ag = reinterpret_cast<const uint4*>(sm + (size_t)r * cols);
  const uint2* eg = reinterpret_cast<const uint2*>(ex + (size_t)r * (cols >> 1));
  const uint4* au = reinterpret_cast<const uint4*>(sm + (size_t)r_up * cols);
  const uint2* eu = reinterpret_cast<const uint2*>(ex + (size_t)r_up * (cols >> 1));
  const uint4* x8 = reinterpret_cast<const uint4*>(x);

  float acc_g = 0.f, acc_u = 0.f;
  for (int q = lane; q < n16; q += 32) {
    const uint4 vg = p12_ld_stream_u4(ag + q);
    const uint2 cg = p12_ld_stream_u2(eg + q);
    const uint4 vu = p12_ld_stream_u4(au + q);
    const uint2 cu = p12_ld_stream_u2(eu + q);
    const uint4 xv0 = p12_ld_ca_u4(x8 + (q << 1));
    const uint4 xv1 = p12_ld_ca_u4(x8 + (q << 1) + 1);
    const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
    const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
    const uint32_t vgs[4] = {vg.x, vg.y, vg.z, vg.w};
    const uint32_t cgs[4] = {cg.x & 0xFFFFu, cg.x >> 16, cg.y & 0xFFFFu, cg.y >> 16};
    const uint32_t vus[4] = {vu.x, vu.y, vu.z, vu.w};
    const uint32_t cus[4] = {cu.x & 0xFFFFu, cu.x >> 16, cu.y & 0xFFFFu, cu.y >> 16};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f0 = __half22float2(j < 2 ? xh0[2 * j] : xh1[2 * (j - 2)]);
      const float2 f1 = __half22float2(j < 2 ? xh0[2 * j + 1] : xh1[2 * (j - 2) + 1]);
      float w0, w1, w2, w3;
      p12_decode4_f32(vgs[j], cgs[j], lut, w0, w1, w2, w3);
      acc_g = fmaf(w0, f0.x, acc_g); acc_g = fmaf(w1, f0.y, acc_g);
      acc_g = fmaf(w2, f1.x, acc_g); acc_g = fmaf(w3, f1.y, acc_g);
      p12_decode4_f32(vus[j], cus[j], lut, w0, w1, w2, w3);
      acc_u = fmaf(w0, f0.x, acc_u); acc_u = fmaf(w1, f0.y, acc_u);
      acc_u = fmaf(w2, f1.x, acc_u); acc_u = fmaf(w3, f1.y, acc_u);
    }
  }
  if (rowptr != nullptr) {
    const int esg = rowptr[r], eeg = rowptr[r + 1];
    for (int i = esg + lane; i < eeg; i += 32) {
      acc_g = fmaf(eval[i], __half2float(x[ecol[i]]), acc_g);
    }
    const int esu = rowptr[r_up], eeu = rowptr[r_up + 1];
    for (int i = esu + lane; i < eeu; i += 32) {
      acc_u = fmaf(eval[i], __half2float(x[ecol[i]]), acc_u);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    acc_g += __shfl_down_sync(0xffffffffu, acc_g, o);
    acc_u += __shfl_down_sync(0xffffffffu, acc_u, o);
  }
  if (lane == 0) {
    float act;
    if (act_type == 0) {
      float g3 = acc_g * acc_g * acc_g;
      act = 0.5f * acc_g * (1.0f + tanhf(0.7978845608028654f * fmaf(0.044715f, g3, acc_g)));
    } else {
      act = acc_g / (1.0f + __expf(-acc_g));
    }
    y[r] = __float2half(act * acc_u);
  }
}

template <int M_BATCH>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 6 : 4) k_gemv_f16_vec8_m(
#else
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 8 : (M_BATCH <= 4 ? 6 : 4)) k_gemv_f16_vec8_m(
#endif
    const __half* __restrict__ w,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int rows,
    int cols) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;
  const int n8 = cols >> 3;
  const uint4* w8 = reinterpret_cast<const uint4*>(w + (size_t)r * cols);
  float acc[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;
  for (int q = lane; q < n8; q += 32) {
    uint4 wv = p12_ld_stream_u4(w8 + q);
    const __half2* wh = reinterpret_cast<const __half2*>(&wv);
    float2 wf0 = __half22float2(wh[0]);
    float2 wf1 = __half22float2(wh[1]);
    float2 wf2 = __half22float2(wh[2]);
    float2 wf3 = __half22float2(wh[3]);
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
      const uint4* x8 = reinterpret_cast<const uint4*>(x + (size_t)m * cols);
      uint4 xv = p12_ld_ca_u4(x8 + q);
      const __half2* xh = reinterpret_cast<const __half2*>(&xv);
      float2 xf0 = __half22float2(xh[0]);
      float2 xf1 = __half22float2(xh[1]);
      float2 xf2 = __half22float2(xh[2]);
      float2 xf3 = __half22float2(xh[3]);
      float a = acc[m];
      a = fmaf(wf0.x, xf0.x, a);
      a = fmaf(wf0.y, xf0.y, a);
      a = fmaf(wf1.x, xf1.x, a);
      a = fmaf(wf1.y, xf1.y, a);
      a = fmaf(wf2.x, xf2.x, a);
      a = fmaf(wf2.y, xf2.y, a);
      a = fmaf(wf3.x, xf3.x, a);
      a = fmaf(wf3.y, xf3.y, a);
      acc[m] = a;
    }
  }
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float t = acc[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      t += __shfl_down_sync(0xffffffffu, t, o);
    }
    if (lane == 0) {
      y[(size_t)m * rows + r] = __float2half(t);
    }
  }
}

// Batched M=2..4 fused gate_up + GeGLU/SwiGLU (32-lane warp-per-pair, reads p12 weights ONCE for all M).
// Uses 4-wide PRMT decode -> __half2 + uint4 x loads + chunked __hfma2 flushed every 8 elems (0 spills).
template <int M_BATCH>
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 6 : (M_BATCH <= 4 ? 4 : 2)) k_gemv_p12_h16_act_m(
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr,
    const int* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int half_rows,
    int cols,
    P12Lut4 lut,
    int act_type) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= half_rows) return;
  const int r_up = r + half_rows;
  const int n16 = cols >> 4;
  const int n4 = cols >> 2;
  const uint4* ag = reinterpret_cast<const uint4*>(sm + (size_t)r * cols);
  const uint2* eg = reinterpret_cast<const uint2*>(ex + (size_t)r * (cols >> 1));
  const uint4* au = reinterpret_cast<const uint4*>(sm + (size_t)r_up * cols);
  const uint2* eu = reinterpret_cast<const uint2*>(ex + (size_t)r_up * (cols >> 1));
  const uint2* x4_base = reinterpret_cast<const uint2*>(x);

  float acc_g[M_BATCH], acc_u[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) { acc_g[m] = 0.f; acc_u[m] = 0.f; }

  for (int q = lane; q < n16; q += 32) {
    const uint4 vg = p12_ld_stream_u4(ag + q);
    const uint2 cg = p12_ld_stream_u2(eg + q);
    const uint4 vu = p12_ld_stream_u4(au + q);
    const uint2 cu = p12_ld_stream_u2(eu + q);
    const uint32_t vg_arr[4] = {vg.x, vg.y, vg.z, vg.w};
    const uint32_t cg_arr[4] = {cg.x & 0xFFFFu, cg.x >> 16, cg.y & 0xFFFFu, cg.y >> 16};
    const uint32_t vu_arr[4] = {vu.x, vu.y, vu.z, vu.w};
    const uint32_t cu_arr[4] = {cu.x & 0xFFFFu, cu.x >> 16, cu.y & 0xFFFFu, cu.y >> 16};

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      float wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
      p12_decode4_f32(vg_arr[sub], cg_arr[sub], lut, wg0, wg1, wg2, wg3);
      p12_decode4_f32(vu_arr[sub], cu_arr[sub], lut, wu0, wu1, wu2, wu3);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint2 xv = __ldg(x4_base + (size_t)m * n4 + (q << 2) + sub);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        float g = acc_g[m], u = acc_u[m];
        g = fmaf(wg0, f0.x, g); g = fmaf(wg1, f0.y, g);
        g = fmaf(wg2, f1.x, g); g = fmaf(wg3, f1.y, g);
        u = fmaf(wu0, f0.x, u); u = fmaf(wu1, f0.y, u);
        u = fmaf(wu2, f1.x, u); u = fmaf(wu3, f1.y, u);
        acc_g[m] = g;
        acc_u[m] = u;
      }
    }
  }
  if (rowptr != nullptr) {
    const int esg = __ldg(rowptr + r), eeg = __ldg(rowptr + r + 1);
    for (int i = esg + lane; i < eeg; i += 32) {
      const int c = __ldg(ecol + i);
      const float ev = __ldg(eval + i);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc_g[m] = fmaf(ev, __half2float(__ldg(x + (size_t)m * cols + c)), acc_g[m]);
      }
    }
    const int esu = __ldg(rowptr + r_up), eeu = __ldg(rowptr + r_up + 1);
    for (int i = esu + lane; i < eeu; i += 32) {
      const int c = __ldg(ecol + i);
      const float ev = __ldg(eval + i);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc_u[m] = fmaf(ev, __half2float(__ldg(x + (size_t)m * cols + c)), acc_u[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float g = acc_g[m], up = acc_u[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      g += __shfl_down_sync(0xffffffffu, g, o);
      up += __shfl_down_sync(0xffffffffu, up, o);
    }
    if (lane == 0) {
      float act;
      if (act_type == 0) {
        float g3 = g * g * g;
        act = 0.5f * g * (1.0f + tanhf(0.7978845608028654f * fmaf(0.044715f, g3, g)));
      } else {
        act = g / (1.0f + __expf(-g));
      }
      y[(size_t)m * half_rows + r] = __float2half(act * up);
    }
  }
}

__device__ __forceinline__ float block_reduce_sum_256(float val) {
  __shared__ float warp_sums[8];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, o);
  }
  if (lane == 0) warp_sums[wid] = val;
  __syncthreads();
  float total = 0.0f;
  if (wid == 0) {
    total = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      total += __shfl_down_sync(0xffffffffu, total, o);
    }
    if (lane == 0) warp_sums[0] = total;
  }
  __syncthreads();
  return warp_sums[0];
}

// Fused M=1: post_norm(x, w_post) + res -> res_out, then pre_norm(res_out, w_pre) -> norm_out.
// Vectorized 128-bit (8 halves/load) register-cached path for N <= 6144 && (N % 8 == 0).
__global__ void __launch_bounds__(256, 4) k_gemma4_post_add_pre_norm_h16(
    const __half* __restrict__ x,
    const __half* __restrict__ res,
    const __half* __restrict__ w_post,
    const __half* __restrict__ w_pre,
    __half* __restrict__ res_out,
    __half* __restrict__ norm_out,
    int N,
    float eps) {
  const size_t row_off = (size_t)blockIdx.x * N;
  x += row_off;
  res += row_off;
  res_out += row_off;
  norm_out += row_off;
  int tid = threadIdx.x;
  if ((N & 7) == 0 && N <= 6144) {
    const int n8 = N >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* r4 = reinterpret_cast<const uint4*>(res);
    const uint4* wp4 = reinterpret_cast<const uint4*>(w_post);
    const uint4* wpre4 = reinterpret_cast<const uint4*>(w_pre);
    uint4* ro4 = reinterpret_cast<uint4*>(res_out);
    uint4* no4 = reinterpret_cast<uint4*>(norm_out);
    float buf[3][8];
    float ss1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      int idx = tid + (k << 8);
      if (idx < n8) {
        uint4 v = __ldg(x4 + idx);
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(h[j]);
          buf[k][2 * j] = f.x;
          buf[k][2 * j + 1] = f.y;
          ss1 = fmaf(f.x, f.x, ss1);
          ss1 = fmaf(f.y, f.y, ss1);
        }
      }
    }
    float inv1 = rsqrtf(block_reduce_sum_256(ss1) / (float)N + eps);
    float ss2 = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      int idx = tid + (k << 8);
      if (idx < n8) {
        uint4 wv = __ldg(wp4 + idx);
        uint4 rv = __ldg(r4 + idx);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        const __half2* rh = reinterpret_cast<const __half2*>(&rv);
        __half2 out_h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 wf = __half22float2(wh[j]);
          float2 rf = __half22float2(rh[j]);
          float hn0 = __half2float(__float2half(buf[k][2 * j] * inv1 * wf.x));
          float hn1 = __half2float(__float2half(buf[k][2 * j + 1] * inv1 * wf.y));
          __half2 rnew = __floats2half2_rn(hn0 + rf.x, hn1 + rf.y);
          out_h[j] = rnew;
          float2 rnf = __half22float2(rnew);
          buf[k][2 * j] = rnf.x;
          buf[k][2 * j + 1] = rnf.y;
          ss2 = fmaf(rnf.x, rnf.x, ss2);
          ss2 = fmaf(rnf.y, rnf.y, ss2);
        }
        ro4[idx] = *reinterpret_cast<const uint4*>(out_h);
      }
    }
    float inv2 = rsqrtf(block_reduce_sum_256(ss2) / (float)N + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      int idx = tid + (k << 8);
      if (idx < n8) {
        uint4 wv = __ldg(wpre4 + idx);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        __half2 out_h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 wf = __half22float2(wh[j]);
          out_h[j] = __floats2half2_rn(buf[k][2 * j] * inv2 * wf.x, buf[k][2 * j + 1] * inv2 * wf.y);
        }
        no4[idx] = *reinterpret_cast<const uint4*>(out_h);
      }
    }
    return;
  }
  extern __shared__ float sh[];
  float ss1 = 0.0f;
  for (int i = tid; i < N; i += 256) {
    float v = __half2float(x[i]);
    sh[i] = v;
    ss1 = fmaf(v, v, ss1);
  }
  float inv1 = rsqrtf(block_reduce_sum_256(ss1) / (float)N + eps);
  float ss2 = 0.0f;
  for (int i = tid; i < N; i += 256) {
    float hn = __half2float(__float2half(sh[i] * inv1 * __half2float(w_post[i])));
    __half rh = __float2half(hn + __half2float(res[i]));
    res_out[i] = rh;
    float rf = __half2float(rh);
    sh[i] = rf;
    ss2 = fmaf(rf, rf, ss2);
  }
  float inv2 = rsqrtf(block_reduce_sum_256(ss2) / (float)N + eps);
  for (int i = tid; i < N; i += 256) {
    norm_out[i] = __float2half(sh[i] * inv2 * __half2float(w_pre[i]));
  }
}

// Fused M=1: (post_norm(x, w_post) + res) * scalar -> out.
// Vectorized 128-bit (8 halves/load) register-cached path for N <= 6144 && (N % 8 == 0).
__global__ void __launch_bounds__(256, 4) k_gemma4_post_add_scale_h16(
    const __half* __restrict__ x,
    const __half* __restrict__ res,
    const __half* __restrict__ w_post,
    const __half* __restrict__ scalar,
    __half* __restrict__ out,
    int N,
    float eps) {
  const size_t row_off = (size_t)blockIdx.x * N;
  x += row_off;
  res += row_off;
  out += row_off;
  int tid = threadIdx.x;
  if ((N & 7) == 0 && N <= 6144) {
    const int n8 = N >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* r4 = reinterpret_cast<const uint4*>(res);
    const uint4* wp4 = reinterpret_cast<const uint4*>(w_post);
    uint4* o4 = reinterpret_cast<uint4*>(out);
    float buf[3][8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      int idx = tid + (k << 8);
      if (idx < n8) {
        uint4 v = __ldg(x4 + idx);
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(h[j]);
          buf[k][2 * j] = f.x;
          buf[k][2 * j + 1] = f.y;
          ss = fmaf(f.x, f.x, ss);
          ss = fmaf(f.y, f.y, ss);
        }
      }
    }
    float inv = rsqrtf(block_reduce_sum_256(ss) / (float)N + eps);
    float sc = __half2float(scalar[0]);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      int idx = tid + (k << 8);
      if (idx < n8) {
        uint4 wv = __ldg(wp4 + idx);
        uint4 rv = __ldg(r4 + idx);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        const __half2* rh = reinterpret_cast<const __half2*>(&rv);
        __half2 out_h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 wf = __half22float2(wh[j]);
          float2 rf = __half22float2(rh[j]);
          float hn0 = __half2float(__float2half(buf[k][2 * j] * inv * wf.x));
          float hn1 = __half2float(__float2half(buf[k][2 * j + 1] * inv * wf.y));
          float r0 = __half2float(__float2half(hn0 + rf.x));
          float r1 = __half2float(__float2half(hn1 + rf.y));
          out_h[j] = __floats2half2_rn(r0 * sc, r1 * sc);
        }
        o4[idx] = *reinterpret_cast<const uint4*>(out_h);
      }
    }
    return;
  }
  extern __shared__ float sh[];
  float ss = 0.0f;
  for (int i = tid; i < N; i += 256) {
    float v = __half2float(x[i]);
    sh[i] = v;
    ss = fmaf(v, v, ss);
  }
  float inv = rsqrtf(block_reduce_sum_256(ss) / (float)N + eps);
  float sc = __half2float(scalar[0]);
  for (int i = tid; i < N; i += 256) {
    float hn = __half2float(__float2half(sh[i] * inv * __half2float(w_post[i])));
    float r = __half2float(__float2half(hn + __half2float(res[i])));
    out[i] = __float2half(r * sc);
  }
}

// Fused M=1: split(qkv) + q_norm + k_norm + v_norm(no weight) + NeoX RoPE(q, k).
__global__ void __launch_bounds__(256, 4) k_gemma4_qkv_norm_rope_h16(
    const __half* __restrict__ qkv,
    const __half* __restrict__ q_w,
    const __half* __restrict__ k_w,
    const __half* __restrict__ cos_sin,
    const int64_t* __restrict__ pos_ptr,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    int nq,
    int nkv,
    int D,
    int rot_dim,
    float eps) {
  extern __shared__ float sh[];
  int bid = blockIdx.x;
  int m = blockIdx.y;
  int tid = threadIdx.x;
  int kind = (bid < nq) ? 0 : (bid < nq + nkv ? 1 : 2);
  const __half* src = qkv + (size_t)m * (nq + 2 * nkv) * D + (size_t)bid * D;
  __half* dst = (kind == 0) ? (q_out + (size_t)m * nq * D + (size_t)bid * D)
              : (kind == 1) ? (k_out + (size_t)m * nkv * D + (size_t)(bid - nq) * D)
                            : (v_out + (size_t)m * nkv * D + (size_t)(bid - nq - nkv) * D);
  const __half* w = (kind == 0) ? q_w : (kind == 1 ? k_w : nullptr);

  float ss = 0.0f;
  for (int i = tid; i < D; i += 256) {
    float v = __half2float(src[i]);
    sh[i] = v;
    ss = fmaf(v, v, ss);
  }
  float inv = rsqrtf(block_reduce_sum_256(ss) / (float)D + eps);
  if (kind == 2) {
    for (int i = tid; i < D; i += 256) {
      dst[i] = __float2half(sh[i] * inv);
    }
    return;
  }
  for (int i = tid; i < D; i += 256) {
    sh[i] = __half2float(__float2half(sh[i] * inv * __half2float(w[i])));
  }
  __syncthreads();
  int rot_half = rot_dim >> 1;
  int64_t pos = pos_ptr[m];
  const __half* cs = cos_sin + (size_t)pos * rot_dim;
  for (int i = tid; i < rot_half; i += 256) {
    float c = __half2float(cs[i]);
    float s = __half2float(cs[i + rot_half]);
    float x1 = sh[i];
    float x2 = sh[i + rot_half];
    dst[i] = __float2half(x1 * c - x2 * s);
    dst[i + rot_half] = __float2half(x2 * c + x1 * s);
  }
  for (int i = rot_dim + tid; i < D; i += 256) {
    dst[i] = __float2half(sh[i]);
  }
}

__global__ void __launch_bounds__(256, 4) k_unpack_bf16_vec16(const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
                                    uint16_t* __restrict__ out, size_t n16, P12Lut4 lut) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n16) return;
  uint4 sv = p12_ld_stream_u4((const uint4*)sm + i);
  uint2 ev = p12_ld_stream_u2((const uint2*)ex + i);
  uint32_t o0, o1, o2, o3, o4, o5, o6, o7;
  p12_decode4_bf16x2(sv.x, ev.x & 0xFFFFu, lut, o0, o1);
  p12_decode4_bf16x2(sv.y, ev.x >> 16, lut, o2, o3);
  p12_decode4_bf16x2(sv.z, ev.y & 0xFFFFu, lut, o4, o5);
  p12_decode4_bf16x2(sv.w, ev.y >> 16, lut, o6, o7);
  uint4* out16 = (uint4*)out;
  out16[2 * i] = make_uint4(o0, o1, o2, o3);
  out16[2 * i + 1] = make_uint4(o4, o5, o6, o7);
  p12_pdl_trigger();
}

__global__ void __launch_bounds__(256, 4) k_unpack_bf16_u16(const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
                                  uint16_t* __restrict__ out, size_t total, P12Lut4 lut) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  uint8_t pb = ex[i >> 1];
  uint32_t code = (i & 1u) ? ((pb >> 4) & 0xFu) : (pb & 0xFu);
  out[i] = decode_p12_u16_scalar(sm[i], code, lut);
}

__global__ void __launch_bounds__(256, 4) k_esc_bf16_u16(const int* __restrict__ rowptr, const int* __restrict__ ecol,
                               const float* __restrict__ eval, uint16_t* __restrict__ out,
                               int rows, int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int s0 = __ldg(rowptr + r), s1 = __ldg(rowptr + r + 1);
  if (s0 >= s1) return;
  p12_pdl_wait();
  for (int j = s0; j < s1; j++) {
    out[(size_t)r * cols + __ldg(ecol + j)] = (uint16_t)(__float_as_uint(__ldg(eval + j)) >> 16);
  }
}

template <int MB>
__global__ void __launch_bounds__(128, MB <= 2 ? 8 : 6) k_gemv_p12_bf16_vec16(
    const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr, const int* __restrict__ ecol,
    const float* __restrict__ eval, const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y, int rows, int cols, P12Lut4 lut) {
  int w = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int r = blockIdx.x * 4 + w;
  if (r >= rows) return;
  const uint4* sm16 = (const uint4*)(sm + (size_t)r * cols);
  const uint2* ex8 = (const uint2*)(ex + (size_t)r * (cols >> 1));
  const int cols4 = cols >> 2;
  float acc[MB];
#pragma unroll
  for (int m = 0; m < MB; ++m) acc[m] = 0.f;
  int n16 = cols >> 4;
  p12_pdl_wait();
  for (int q = lane; q < n16; q += 32) {
    uint4 sv = p12_ld_stream_u4(sm16 + q);
    uint2 ev = p12_ld_stream_u2(ex8 + q);
    uint32_t s[4] = {sv.x, sv.y, sv.z, sv.w};
    uint32_t c[4] = {ev.x & 0xFFFFu, ev.x >> 16, ev.y & 0xFFFFu, ev.y >> 16};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float w0, w1, w2, w3;
      p12_decode4_f32(s[j], c[j], lut, w0, w1, w2, w3);
      const int col4 = (q << 2) + j;
#pragma unroll
      for (int m = 0; m < MB; ++m) {
        const uint2* xm = reinterpret_cast<const uint2*>(x) + (size_t)m * cols4 + col4;
        uint2 xv = p12_ld_ca_u2(xm);
        float a = acc[m];
        a = fmaf(w0, bf16_to_f32((uint16_t)(xv.x & 0xFFFFu)), a);
        a = fmaf(w1, bf16_to_f32((uint16_t)(xv.x >> 16)), a);
        a = fmaf(w2, bf16_to_f32((uint16_t)(xv.y & 0xFFFFu)), a);
        a = fmaf(w3, bf16_to_f32((uint16_t)(xv.y >> 16)), a);
        acc[m] = a;
      }
    }
  }
  if (rowptr != nullptr) {
    int s0 = __ldg(rowptr + r), s1 = __ldg(rowptr + r + 1);
    for (int i = s0 + lane; i < s1; i += 32) {
      int c = __ldg(ecol + i);
      float ev = __ldg(eval + i);
#pragma unroll
      for (int m = 0; m < MB; ++m) {
        acc[m] = fmaf(ev, bf16_to_f32(p12_ld_ca_u16(x + (size_t)m * cols + c)), acc[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MB; ++m) {
    for (int o = 16; o > 0; o >>= 1) acc[m] += __shfl_down_sync(0xffffffffu, acc[m], o);
    if (lane == 0) y[(size_t)m * rows + r] = f32_to_bf16_rn(acc[m]);
  }
  p12_pdl_trigger();
}

template <int MB>
__global__ void __launch_bounds__(128, MB <= 2 ? 6 : 4) k_gemv_p12_bf16_act_m(
    const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ex,
    const int* __restrict__ rowptr, const int* __restrict__ ecol,
    const float* __restrict__ eval, const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y, int half_rows, int cols, P12Lut4 lut, int act_type) {
  int w = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int r = blockIdx.x * 4 + w;
  if (r >= half_rows) return;
  int r_u = r + half_rows;
  const uint4* smg = (const uint4*)(sm + (size_t)r * cols);
  const uint2* exg = (const uint2*)(ex + (size_t)r * (cols >> 1));
  const uint4* smu = (const uint4*)(sm + (size_t)r_u * cols);
  const uint2* exu = (const uint2*)(ex + (size_t)r_u * (cols >> 1));
  const int cols4 = cols >> 2;
  float ag[MB], au[MB];
#pragma unroll
  for (int m = 0; m < MB; ++m) { ag[m] = 0.f; au[m] = 0.f; }
  int n16 = cols >> 4;
  p12_pdl_wait();
  for (int q = lane; q < n16; q += 32) {
    uint4 svg = p12_ld_stream_u4(smg + q), svu = p12_ld_stream_u4(smu + q);
    uint2 evg = p12_ld_stream_u2(exg + q), evu = p12_ld_stream_u2(exu + q);
    uint32_t sg[4] = {svg.x, svg.y, svg.z, svg.w};
    uint32_t cg[4] = {evg.x & 0xFFFFu, evg.x >> 16, evg.y & 0xFFFFu, evg.y >> 16};
    uint32_t su[4] = {svu.x, svu.y, svu.z, svu.w};
    uint32_t cu[4] = {evu.x & 0xFFFFu, evu.x >> 16, evu.y & 0xFFFFu, evu.y >> 16};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
      p12_decode4_f32(sg[j], cg[j], lut, wg0, wg1, wg2, wg3);
      p12_decode4_f32(su[j], cu[j], lut, wu0, wu1, wu2, wu3);
      const int col4 = (q << 2) + j;
#pragma unroll
      for (int m = 0; m < MB; ++m) {
        const uint2* xm = reinterpret_cast<const uint2*>(x) + (size_t)m * cols4 + col4;
        uint2 xv = p12_ld_ca_u2(xm);
        float f0 = bf16_to_f32((uint16_t)(xv.x & 0xFFFFu));
        float f1 = bf16_to_f32((uint16_t)(xv.x >> 16));
        float f2 = bf16_to_f32((uint16_t)(xv.y & 0xFFFFu));
        float f3 = bf16_to_f32((uint16_t)(xv.y >> 16));
        float g = ag[m];
        g = fmaf(wg0, f0, g); g = fmaf(wg1, f1, g); g = fmaf(wg2, f2, g); g = fmaf(wg3, f3, g);
        ag[m] = g;
        float u = au[m];
        u = fmaf(wu0, f0, u); u = fmaf(wu1, f1, u); u = fmaf(wu2, f2, u); u = fmaf(wu3, f3, u);
        au[m] = u;
      }
    }
  }
  if (rowptr != nullptr) {
    int sg0 = __ldg(rowptr + r), sg1 = __ldg(rowptr + r + 1);
    for (int i = sg0 + lane; i < sg1; i += 32) {
      int c = __ldg(ecol + i);
      float ev = __ldg(eval + i);
#pragma unroll
      for (int m = 0; m < MB; ++m) {
        ag[m] = fmaf(ev, bf16_to_f32(p12_ld_ca_u16(x + (size_t)m * cols + c)), ag[m]);
      }
    }
    int su0 = __ldg(rowptr + r_u), su1 = __ldg(rowptr + r_u + 1);
    for (int i = su0 + lane; i < su1; i += 32) {
      int c = __ldg(ecol + i);
      float ev = __ldg(eval + i);
#pragma unroll
      for (int m = 0; m < MB; ++m) {
        au[m] = fmaf(ev, bf16_to_f32(p12_ld_ca_u16(x + (size_t)m * cols + c)), au[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MB; ++m) {
    for (int o = 16; o > 0; o >>= 1) {
      ag[m] += __shfl_down_sync(0xffffffffu, ag[m], o);
      au[m] += __shfl_down_sync(0xffffffffu, au[m], o);
    }
    if (lane == 0) {
      float g = ag[m];
      float act = (act_type == 0)
          ? (0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))))
          : (g / (1.0f + expf(-g)));
      y[(size_t)m * half_rows + r] = f32_to_bf16_rn(act * au[m]);
    }
  }
  p12_pdl_trigger();
}

extern "C" {
void gemv_p12(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
              const void* x, void* y, int rows, int cols, int64_t lut_lo, int64_t lut_hi, int threads, void* stream) {
  const P12Lut4 lut = p12_make_lut4((uint64_t)lut_lo, (uint64_t)lut_hi);
  k_gemv_p12<<<rows, threads, 0, (cudaStream_t)stream>>>(
      (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
      (const float*)eval, (const float*)x, (float*)y, cols, lut);
}

void gemv_p12_h16(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
                  const void* x, void* y, int M, int rows, int cols, int64_t lut_lo, int64_t lut_hi, void* stream) {
  const P12Lut4 lut = p12_make_lut4((uint64_t)lut_lo, (uint64_t)lut_hi);
  const int grid = (rows + 3) >> 2;
  const bool vec16 = ((cols & 15) == 0) && (((uintptr_t)sm & 15) == 0) &&
                     (((uintptr_t)ex & 7) == 0);
  cudaStream_t s = (cudaStream_t)stream;
  const __half* xp = (const __half*)x;
  __half* yp = (__half*)y;
  if (M == 1 && vec16 && (((uintptr_t)xp & 15) == 0) && rows >= 4096 && rows <= 6144 && cols <= 6144) {
    p12_launch_pdl(k_gemv_p12_h16_vec16_hw, dim3((rows + 7) >> 3), 128, 0, s,
        (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
        (const float*)eval, xp, yp, rows, cols, lut);
    return;
  }
#define LAUNCH_H16(MB, XP, YP) \
  if (vec16 && (((uintptr_t)(XP) & 15) == 0)) { \
    p12_launch_pdl(k_gemv_p12_h16_vec16<MB>, dim3(grid), 128, 0, s, \
        (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol, \
        (const float*)eval, (XP), (YP), rows, cols, lut); \
  } else { \
    k_gemv_p12_h16_vec4<MB><<<grid, 128, 0, s>>>( \
        (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol, \
        (const float*)eval, (XP), (YP), rows, cols, lut); \
  }
  int off = 0;
  while (off < M) {
    int rem = M - off;
    const __half* xcur = xp + (size_t)off * cols;
    __half* ycur = yp + (size_t)off * rows;
    if (rem >= 16) {
      LAUNCH_H16(16, xcur, ycur);
      off += 16;
    } else if (rem >= 8) {
      LAUNCH_H16(8, xcur, ycur);
      off += 8;
    } else if (rem == 7) {
      LAUNCH_H16(7, xcur, ycur);
      off += 7;
    } else if (rem == 6) {
      LAUNCH_H16(6, xcur, ycur);
      off += 6;
    } else if (rem == 5) {
      LAUNCH_H16(5, xcur, ycur);
      off += 5;
    } else if (rem >= 4) {
      LAUNCH_H16(4, xcur, ycur);
      off += 4;
    } else if (rem == 3) {
      LAUNCH_H16(3, xcur, ycur);
      off += 3;
    } else if (rem == 2) {
      LAUNCH_H16(2, xcur, ycur);
      off += 2;
    } else {
      LAUNCH_H16(1, xcur, ycur);
      off += 1;
    }
  }
#undef LAUNCH_H16
}

void unpack_h16(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
                void* out, int rows, int cols, int64_t lut_lo, int64_t lut_hi, void* stream) {
  const P12Lut4 lut = p12_make_lut4((uint64_t)lut_lo, (uint64_t)lut_hi);
  size_t total = (size_t)rows * cols;
  if ((total & 15) == 0 && (((uintptr_t)sm & 15) == 0) && (((uintptr_t)ex & 7) == 0) && (((uintptr_t)out & 15) == 0)) {
    size_t n16 = total >> 4;
    p12_launch_pdl(k_unpack_h16_vec16, dim3((unsigned)((n16 + 255) / 256)), 256, 0, (cudaStream_t)stream,
        (const uint8_t*)sm, (const uint8_t*)ex, (__half*)out, n16, lut);
  } else {
    size_t n4 = total >> 2;
    k_unpack_h16<<<(unsigned)((n4 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)sm, (const uint8_t*)ex, (__half*)out, n4, lut);
  }
  if (rowptr != nullptr) {
    p12_launch_pdl(k_esc_h16, dim3((rows + 255) / 256), 256, 0, (cudaStream_t)stream,
        (const int*)rowptr, (const int*)ecol, (const float*)eval, (__half*)out, rows, cols);
  }
}

void unpack_h16_scaled(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
                       void* out, int rows, int cols, int64_t lut_lo, int64_t lut_hi, float esc_scale, void* stream) {
  const P12Lut4 lut = p12_make_lut4((uint64_t)lut_lo, (uint64_t)lut_hi);
  size_t total = (size_t)rows * cols;
  if ((total & 15) == 0 && (((uintptr_t)sm & 15) == 0) && (((uintptr_t)ex & 7) == 0) && (((uintptr_t)out & 15) == 0)) {
    size_t n16 = total >> 4;
    p12_launch_pdl(k_unpack_h16_vec16, dim3((unsigned)((n16 + 255) / 256)), 256, 0, (cudaStream_t)stream,
        (const uint8_t*)sm, (const uint8_t*)ex, (__half*)out, n16, lut);
  } else {
    size_t n4 = total >> 2;
    k_unpack_h16<<<(unsigned)((n4 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)sm, (const uint8_t*)ex, (__half*)out, n4, lut);
  }
  if (rowptr != nullptr) {
    p12_launch_pdl(k_esc_h16_scaled, dim3((rows + 255) / 256), 256, 0, (cudaStream_t)stream,
        (const int*)rowptr, (const int*)ecol, (const float*)eval, (__half*)out, rows, cols, esc_scale);
  }
}

void esc_oob_rows_h16(
    const void* oob_rows, const void* rowptr, const void* ecol, const void* eval,
    const void* x, void* out, int M, int rows, int cols, float esc_scale, int n_oob_rows, void* stream) {
  if (n_oob_rows <= 0 || M <= 0 || oob_rows == nullptr || rowptr == nullptr) return;
  const int bx = (n_oob_rows < 256) ? ((n_oob_rows + 31) & ~31) : 256;
  dim3 grid((unsigned)((n_oob_rows + bx - 1) / bx), (unsigned)((M + 7) >> 3));
  k_esc_oob_rows_h16<<<grid, bx, 0, (cudaStream_t)stream>>>(
      (const int*)oob_rows, (const int*)rowptr, (const int*)ecol, (const float*)eval,
      (const __half*)x, (__half*)out, M, rows, cols, esc_scale, n_oob_rows);
}

void unpack_bf16_u16(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
                     void* out, int rows, int cols, int64_t lut_lo, int64_t lut_hi, void* stream) {
  const P12Lut4 lut = p12_make_lut4((uint64_t)lut_lo, (uint64_t)lut_hi);
  size_t total = (size_t)rows * cols;
  if ((total & 15) == 0 && (((uintptr_t)sm & 15) == 0) && (((uintptr_t)ex & 7) == 0) && (((uintptr_t)out & 15) == 0)) {
    size_t n16 = total >> 4;
    p12_launch_pdl(k_unpack_bf16_vec16, dim3((unsigned)((n16 + 255) / 256)), 256, 0, (cudaStream_t)stream,
        (const uint8_t*)sm, (const uint8_t*)ex, (uint16_t*)out, n16, lut);
  } else {
    k_unpack_bf16_u16<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)sm, (const uint8_t*)ex, (uint16_t*)out, total, lut);
  }
  if (rowptr != nullptr) {
    p12_launch_pdl(k_esc_bf16_u16, dim3((rows + 255) / 256), 256, 0, (cudaStream_t)stream,
        (const int*)rowptr, (const int*)ecol, (const float*)eval, (uint16_t*)out, rows, cols);
  }
}

void gemv_p12_bf16(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
                   const void* x, void* y, int M, int rows, int cols, int64_t lut_lo, int64_t lut_hi, void* stream) {
  if ((cols & 15) != 0) {
    fprintf(stderr, "[p12] gemv_p12_bf16 requires cols %% 16 == 0, got %d\n", cols);
    abort();
  }
  const P12Lut4 lut = p12_make_lut4((uint64_t)lut_lo, (uint64_t)lut_hi);
  const int grid = (rows + 3) >> 2;
  cudaStream_t s = (cudaStream_t)stream;
  const uint16_t* xp = (const uint16_t*)x;
  uint16_t* yp = (uint16_t*)y;
  int off = 0;
  while (off < M) {
    int rem = M - off;
    const uint16_t* xc = xp + (size_t)off * cols;
    uint16_t* yc = yp + (size_t)off * rows;
    if (rem >= 4) {
      p12_launch_pdl(k_gemv_p12_bf16_vec16<4>, dim3(grid), 128, 0, s,
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, rows, cols, lut);
      off += 4;
    } else if (rem == 3) {
      p12_launch_pdl(k_gemv_p12_bf16_vec16<3>, dim3(grid), 128, 0, s,
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, rows, cols, lut);
      off += 3;
    } else if (rem == 2) {
      p12_launch_pdl(k_gemv_p12_bf16_vec16<2>, dim3(grid), 128, 0, s,
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, rows, cols, lut);
      off += 2;
    } else {
      p12_launch_pdl(k_gemv_p12_bf16_vec16<1>, dim3(grid), 128, 0, s,
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, rows, cols, lut);
      off += 1;
    }
  }
}

void gemv_p12_bf16_act_m(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
                         const void* x, void* y, int M, int half_rows, int cols, int64_t lut_lo, int64_t lut_hi, int act_type, void* stream) {
  if ((cols & 15) != 0) {
    fprintf(stderr, "[p12] gemv_p12_bf16_act_m requires cols %% 16 == 0, got %d\n", cols);
    abort();
  }
  const P12Lut4 lut = p12_make_lut4((uint64_t)lut_lo, (uint64_t)lut_hi);
  const int grid = (half_rows + 3) >> 2;
  cudaStream_t s = (cudaStream_t)stream;
  const uint16_t* xp = (const uint16_t*)x;
  uint16_t* yp = (uint16_t*)y;
  int off = 0;
  while (off < M) {
    int rem = M - off;
    const uint16_t* xc = xp + (size_t)off * cols;
    uint16_t* yc = yp + (size_t)off * half_rows;
    if (rem >= 4) {
      p12_launch_pdl(k_gemv_p12_bf16_act_m<4>, dim3(grid), 128, 0, s,
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, lut, act_type);
      off += 4;
    } else if (rem == 3) {
      p12_launch_pdl(k_gemv_p12_bf16_act_m<3>, dim3(grid), 128, 0, s,
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, lut, act_type);
      off += 3;
    } else if (rem == 2) {
      p12_launch_pdl(k_gemv_p12_bf16_act_m<2>, dim3(grid), 128, 0, s,
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, lut, act_type);
      off += 2;
    } else {
      p12_launch_pdl(k_gemv_p12_bf16_act_m<1>, dim3(grid), 128, 0, s,
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, lut, act_type);
      off += 1;
    }
  }
}

void gemv_p12_h16_act(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
                      const void* x, void* y, int half_rows, int cols, int64_t lut_lo, int64_t lut_hi, int act_type, void* stream) {
  const P12Lut4 lut = p12_make_lut4((uint64_t)lut_lo, (uint64_t)lut_hi);
  k_gemv_p12_h16_act_hw<<<(half_rows + 7) >> 3, 128, 0, (cudaStream_t)stream>>>(
      (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
      (const float*)eval, (const __half*)x, (__half*)y, half_rows, cols, lut, act_type);
}

void gemv_p12_h16_act_m(const void* sm, const void* ex, const void* rowptr, const void* ecol, const void* eval,
                        const void* x, void* y, int M, int half_rows, int cols, int64_t lut_lo, int64_t lut_hi, int act_type, void* stream) {
  const P12Lut4 lut = p12_make_lut4((uint64_t)lut_lo, (uint64_t)lut_hi);
  cudaStream_t s = (cudaStream_t)stream;
  const __half* xp = (const __half*)x;
  __half* yp = (__half*)y;
  if (M == 1) {
    k_gemv_p12_h16_act_hw<<<(half_rows + 7) >> 3, 128, 0, s>>>(
        (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
        (const float*)eval, xp, yp, half_rows, cols, lut, act_type);
    return;
  }
  const int grid = (half_rows + 3) >> 2;
  int off = 0;
  while (off < M) {
    int rem = M - off;
    const __half* xc = xp + (size_t)off * cols;
    __half* yc = yp + (size_t)off * half_rows;
    if (rem >= 8) {
      k_gemv_p12_h16_act_m<8><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, lut, act_type);
      off += 8;
    } else if (rem == 7) {
      k_gemv_p12_h16_act_m<7><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, lut, act_type);
      off += 7;
    } else if (rem == 6) {
      k_gemv_p12_h16_act_m<6><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, lut, act_type);
      off += 6;
    } else if (rem == 5) {
      k_gemv_p12_h16_act_m<5><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, lut, act_type);
      off += 5;
    } else if (rem >= 4) {
      k_gemv_p12_h16_act_m<4><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, lut, act_type);
      off += 4;
    } else if (rem == 3) {
      k_gemv_p12_h16_act_m<3><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, lut, act_type);
      off += 3;
    } else if (rem == 2) {
      k_gemv_p12_h16_act_m<2><<<grid, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, lut, act_type);
      off += 2;
    } else {
      k_gemv_p12_h16_act_hw<<<(half_rows + 7) >> 3, 128, 0, s>>>(
          (const uint8_t*)sm, (const uint8_t*)ex, (const int*)rowptr, (const int*)ecol,
          (const float*)eval, xc, yc, half_rows, cols, lut, act_type);
      off += 1;
    }
  }
}

void gemv_f16_vec8(const void* w, const void* x, void* y, int rows, int cols, void* stream) {
  k_gemv_f16_vec8<<<(rows + 3) >> 2, 128, 0, (cudaStream_t)stream>>>(
      (const __half*)w, (const __half*)x, (__half*)y, rows, cols);
}

void gemv_f16_vec8_m(const void* w, const void* x, void* y, int M, int rows, int cols, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  const int grid = (rows + 3) >> 2;
  const __half* xp = (const __half*)x;
  __half* yp = (__half*)y;
  int off = 0;
  while (off < M) {
    int rem = M - off;
    const __half* xc = xp + (size_t)off * cols;
    __half* yc = yp + (size_t)off * rows;
    if (rem >= 4) {
      k_gemv_f16_vec8_m<4><<<grid, 128, 0, s>>>((const __half*)w, xc, yc, rows, cols);
      off += 4;
    } else if (rem == 3) {
      k_gemv_f16_vec8_m<3><<<grid, 128, 0, s>>>((const __half*)w, xc, yc, rows, cols);
      off += 3;
    } else if (rem == 2) {
      k_gemv_f16_vec8_m<2><<<grid, 128, 0, s>>>((const __half*)w, xc, yc, rows, cols);
      off += 2;
    } else {
      k_gemv_f16_vec8<<<grid, 128, 0, s>>>((const __half*)w, xc, yc, rows, cols);
      off += 1;
    }
  }
}

void gemma4_post_add_pre_norm_h16(const void* x, const void* res, const void* w_post, const void* w_pre,
                                  void* res_out, void* norm_out, int N, float eps, void* stream) {
  size_t smem = ((N & 7) == 0 && N <= 6144) ? 0 : (size_t)N * sizeof(float);
  k_gemma4_post_add_pre_norm_h16<<<1, 256, smem, (cudaStream_t)stream>>>(
      (const __half*)x, (const __half*)res, (const __half*)w_post, (const __half*)w_pre,
      (__half*)res_out, (__half*)norm_out, N, eps);
}

void gemma4_post_add_pre_norm_h16_m(const void* x, const void* res, const void* w_post, const void* w_pre,
                                    void* res_out, void* norm_out, int M, int N, float eps, void* stream) {
  size_t smem = ((N & 7) == 0 && N <= 6144) ? 0 : (size_t)N * sizeof(float);
  k_gemma4_post_add_pre_norm_h16<<<M, 256, smem, (cudaStream_t)stream>>>(
      (const __half*)x, (const __half*)res, (const __half*)w_post, (const __half*)w_pre,
      (__half*)res_out, (__half*)norm_out, N, eps);
}

void gemma4_post_add_scale_h16(const void* x, const void* res, const void* w_post, const void* scalar,
                               void* out, int N, float eps, void* stream) {
  size_t smem = ((N & 7) == 0 && N <= 6144) ? 0 : (size_t)N * sizeof(float);
  k_gemma4_post_add_scale_h16<<<1, 256, smem, (cudaStream_t)stream>>>(
      (const __half*)x, (const __half*)res, (const __half*)w_post, (const __half*)scalar,
      (__half*)out, N, eps);
}

void gemma4_post_add_scale_h16_m(const void* x, const void* res, const void* w_post, const void* scalar,
                                 void* out, int M, int N, float eps, void* stream) {
  size_t smem = ((N & 7) == 0 && N <= 6144) ? 0 : (size_t)N * sizeof(float);
  k_gemma4_post_add_scale_h16<<<M, 256, smem, (cudaStream_t)stream>>>(
      (const __half*)x, (const __half*)res, (const __half*)w_post, (const __half*)scalar,
      (__half*)out, N, eps);
}

void gemma4_qkv_norm_rope_h16(const void* qkv, const void* q_w, const void* k_w, const void* cos_sin,
                              const void* pos_ptr, void* q_out, void* k_out, void* v_out,
                              int nq, int nkv, int D, int rot_dim, float eps, void* stream) {
  k_gemma4_qkv_norm_rope_h16<<<dim3(nq + 2 * nkv, 1), 256, (size_t)D * sizeof(float), (cudaStream_t)stream>>>(
      (const __half*)qkv, (const __half*)q_w, (const __half*)k_w, (const __half*)cos_sin,
      (const int64_t*)pos_ptr, (__half*)q_out, (__half*)k_out, (__half*)v_out,
      nq, nkv, D, rot_dim, eps);
}

void gemma4_qkv_norm_rope_h16_m(const void* qkv, const void* q_w, const void* k_w, const void* cos_sin,
                                const void* pos_ptr, void* q_out, void* k_out, void* v_out,
                                int M, int nq, int nkv, int D, int rot_dim, float eps, void* stream) {
  k_gemma4_qkv_norm_rope_h16<<<dim3(nq + 2 * nkv, M), 256, (size_t)D * sizeof(float), (cudaStream_t)stream>>>(
      (const __half*)qkv, (const __half*)q_w, (const __half*)k_w, (const __half*)cos_sin,
      (const int64_t*)pos_ptr, (__half*)q_out, (__half*)k_out, (__half*)v_out,
      nq, nkv, D, rot_dim, eps);
}

size_t p12_l2_persist_max_bytes(int dev) {
  int val = 0;
  if (cudaDeviceGetAttribute(&val, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess || val <= 0) {
    return 0;
  }
  return (size_t)val;
}

int p12_l2_persist_pin(void* ptr, size_t nbytes, float hit_ratio, void* stream) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 0;
  int max_l2 = 0, max_win = 0;
  if (cudaDeviceGetAttribute(&max_l2, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess || max_l2 <= 0) {
    return 0;
  }
  if (cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, dev) != cudaSuccess || max_win <= 0) {
    return 0;
  }
  if (ptr == nullptr || nbytes == 0) return 0;
  // Cap L2 persisting reservation at 50% of hardware max so streaming KV/attention keeps L2 headroom.
  size_t cap_l2 = (size_t)max_l2 >> 1;
  if (cap_l2 == 0) cap_l2 = (size_t)max_l2;
  size_t target_l2 = (nbytes < cap_l2) ? nbytes : cap_l2;
  if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, target_l2) != cudaSuccess) {
    return 0;
  }
  size_t win_bytes = (nbytes < (size_t)max_win) ? nbytes : (size_t)max_win;
  float hr = (hit_ratio > 0.0f && hit_ratio <= 1.0f) ? hit_ratio : 1.0f;
  cudaStreamAttrValue attr{};
  attr.accessPolicyWindow.base_ptr = ptr;
  attr.accessPolicyWindow.num_bytes = win_bytes;
  attr.accessPolicyWindow.hitRatio = hr;
  attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
  attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
  return (cudaStreamSetAttribute((cudaStream_t)stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess)
      ? 1
      : 0;
}

void p12_l2_persist_reset(void* stream) {
  cudaStreamAttrValue attr{};
  attr.accessPolicyWindow.num_bytes = 0;
  cudaStreamSetAttribute((cudaStream_t)stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}
}
