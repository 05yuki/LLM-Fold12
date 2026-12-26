// SPDX-License-Identifier: Apache-2.0
// Shared P12 kernel primitives:
//   - Streaming 1-use weight loads (L2::evict_first + L1::no_allocate + L2::256B on sm_90+)
//   - Coherent L1-cached loads (ld.global.ca on sm_90+ for post-PDL buffers; __ldg on < sm_90)
//   - Programmatic Dependent Launch (PDL / griddepcontrol) on sm_90+ with zero-overhead
//     automatic no-op fallback on sm_70..sm_89 and non-sm_90 binaries.
//   - Branchless 4-wide __byte_perm (PRMT) P12 LUT decode into BF16x2, FP32x4, and FP16x2.
#pragma once

#include <cstddef>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ---- Streaming 1-use weight loads (weights never evict hot activations/KV from L2 on sm_90+) ----
__device__ __forceinline__ uint4 p12_ld_stream_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint4 r;
  asm(
      "{\n\t"
      ".reg .b64 p;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n\t"
      "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], p;\n\t"
      "}"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "l"(ptr));
  return r;
#else
  return __ldcs(ptr);
#endif
}

__device__ __forceinline__ uint2 p12_ld_stream_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint2 r;
  asm(
      "{\n\t"
      ".reg .b64 p;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n\t"
      "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], p;\n\t"
      "}"
      : "=r"(r.x), "=r"(r.y)
      : "l"(ptr));
  return r;
#else
  return __ldcs(ptr);
#endif
}

__device__ __forceinline__ uint32_t p12_ld_stream_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t r;
  asm(
      "{\n\t"
      ".reg .b64 p;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n\t"
      "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.u32 %0, [%1], p;\n\t"
      "}"
      : "=r"(r)
      : "l"(ptr));
  return r;
#else
  return __ldcs(ptr);
#endif
}

// ---- Coherent L1-cached loads (safe immediately after griddepcontrol.wait on sm_90+) ----
// On < sm_90 PDL is a no-op and kernels serialize at stream level, so __ldg avoids any
// scheduling barrier and uses the fast read-only path.
__device__ __forceinline__ uint4 p12_ld_ca_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint4 r;
  asm("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "l"(ptr));
  return r;
#else
  return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint2 p12_ld_ca_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint2 r;
  asm("ld.global.ca.v2.u32 {%0,%1}, [%2];"
      : "=r"(r.x), "=r"(r.y)
      : "l"(ptr));
  return r;
#else
  return __ldg(ptr);
#endif
}

__device__ __forceinline__ float4 p12_ld_ca_f4(const float4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  float4 r;
  asm("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
      : "l"(ptr));
  return r;
#else
  return __ldg(ptr);
#endif
}

__device__ __forceinline__ int32_t p12_ld_ca_i32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  int32_t r;
  asm("ld.global.ca.s32 %0, [%1];" : "=r"(r) : "l"(ptr));
  return r;
#else
  return __ldg(ptr);
#endif
}

__device__ __forceinline__ float p12_ld_ca_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  float r;
  asm("ld.global.ca.f32 %0, [%1];" : "=f"(r) : "l"(ptr));
  return r;
#else
  return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint16_t p12_ld_ca_u16(const uint16_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint16_t r;
  asm("ld.global.ca.u16 %0, [%1];" : "=h"(r) : "l"(ptr));
  return r;
#else
  return __ldg(ptr);
#endif
}

// ---- Branchless 4-wide __byte_perm (PRMT) P12 LUT decode ----
// All production weight/MoE/PLE packers enforce exp_lut[15] == 0 and sm == 0 where code == 15,
// so 4-wide PRMT decode is 100% bit-exact with zero per-element branches.
struct P12Lut4 {
  uint32_t w0;  // exp_lut[0..3]
  uint32_t w1;  // exp_lut[4..7]
  uint32_t w2;  // exp_lut[8..11]
  uint32_t w3;  // exp_lut[12..15] (byte 15 == 0)
};

__device__ __host__ __forceinline__ P12Lut4 p12_make_lut4(uint64_t lo, uint64_t hi) {
  return P12Lut4{
      static_cast<uint32_t>(lo & 0xFFFFFFFFu),
      static_cast<uint32_t>(lo >> 32),
      static_cast<uint32_t>(hi & 0xFFFFFFFFu),
      static_cast<uint32_t>(hi >> 32),
  };
}

__device__ __forceinline__ P12Lut4 p12_load_expert_lut4(const uint8_t* exp_luts, int e) {
  const uint4 v = __ldg(reinterpret_cast<const uint4*>(exp_luts + (size_t)e * 16));
  return P12Lut4{v.x, v.y, v.z, v.w};
}

__device__ __forceinline__ uint32_t p12_lut_exp4(uint32_t c4, P12Lut4 lut) {
  const uint32_t sel = c4 & 0x7777u;
  const uint32_t e_lo = __byte_perm(lut.w0, lut.w1, sel);
  const uint32_t e_hi = __byte_perm(lut.w2, lut.w3, sel);
  const uint32_t m = __byte_perm(0u, 0xFFFFFFFFu, (c4 >> 1) & 0x4444u);
  return (e_lo & ~m) | (e_hi & m);
}

__device__ __forceinline__ void p12_decode4_bf16x2(
    uint32_t sm4, uint32_t c4, P12Lut4 lut, uint32_t& bf01, uint32_t& bf23) {
  const uint32_t exp4 = p12_lut_exp4(c4, lut);
  const uint32_t sm01 = __byte_perm(sm4, 0u, 0x4140u);
  const uint32_t ex01 = __byte_perm(exp4, 0u, 0x4140u);
  bf01 = ((sm01 & 0x00800080u) << 8) | (ex01 << 7) | (sm01 & 0x007F007Fu);
  const uint32_t sm23 = __byte_perm(sm4, 0u, 0x4342u);
  const uint32_t ex23 = __byte_perm(exp4, 0u, 0x4342u);
  bf23 = ((sm23 & 0x00800080u) << 8) | (ex23 << 7) | (sm23 & 0x007F007Fu);
}

__device__ __forceinline__ void p12_decode4_f32(
    uint32_t sm4, uint32_t c4, P12Lut4 lut,
    float& w0, float& w1, float& w2, float& w3) {
  uint32_t bf01, bf23;
  p12_decode4_bf16x2(sm4, c4, lut, bf01, bf23);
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

// Compute optimal signed power-of-2 shift S in [-126, 126] mapping [e_min, e_max]
// (with e_max - e_min <= 32) bit-exactly into FP16 exact-for-BF16 range [110, 142].
// Note: FP16 subnormals with exponent 110..112 still hold 7..9 mantissa bits (>= BF16's 7 bits),
// so EVERY BF16 value in [110, 142] converts to FP16 with zero rounding error!
__device__ __host__ __forceinline__ int p12_opt_shift_for_range(int e_min, int e_max) {
  if (e_min >= 110 && e_max <= 142) return 0;
  int s_lo = 110 - e_min;
  if (s_lo < -126) s_lo = -126;
  int s_hi = 142 - e_max;
  if (s_hi > 126) s_hi = 126;
  int s = 141 - e_max;
  if (s < s_lo) s = s_lo;
  if (s > s_hi) s = s_hi;
  return s;
}

__device__ __forceinline__ int p12_compute_lut_h16_shift(P12Lut4 lut) {
  int e_min = 255, e_max = 0;
  const uint32_t words[4] = {lut.w0, lut.w1, lut.w2, lut.w3 & 0x00FFFFFFu};
#pragma unroll
  for (int wi = 0; wi < 4; ++wi) {
    uint32_t w = words[wi];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
      int e = (int)((w >> (bi << 3)) & 0xFFu);
      if (e > 0) {
        if (e < e_min) e_min = e;
        if (e > e_max) e_max = e;
      }
    }
  }
  if (e_min == 255 || (e_min >= 110 && e_max <= 142)) return 0;
  return p12_opt_shift_for_range(e_min, e_max);
}

__device__ __forceinline__ P12Lut4 p12_shift_lut4(P12Lut4 lut, int shift) {
  if (shift == 0) return lut;
  uint32_t words[4] = {lut.w0, lut.w1, lut.w2, lut.w3 & 0x00FFFFFFu};
#pragma unroll
  for (int wi = 0; wi < 4; ++wi) {
    uint32_t w = words[wi];
    uint32_t out = 0u;
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
      int e = (int)((w >> (bi << 3)) & 0xFFu);
      if (e > 0) {
        int es = e + shift;
        if (es < 1) es = 1;
        if (es > 254) es = 254;
        out |= ((uint32_t)es << (bi << 3));
      }
    }
    words[wi] = out;
  }
  return {words[0], words[1], words[2], words[3]};
}

// Extract next exponent window (width <= 30) strictly above prev_max_e.
// Exponents outside [w_min, w_max] are masked to 0 (which decode to +-0.0 in FP16
// without any branch or extra instruction in p12_decode4_h2).
__device__ __forceinline__ bool p12_next_lut_window(
    P12Lut4 lut_raw, int prev_max_e, P12Lut4& out_lut, int& out_shift, int& out_max_e) {
  const uint32_t words[4] = {lut_raw.w0, lut_raw.w1, lut_raw.w2, lut_raw.w3 & 0x00FFFFFFu};
  int w_min = 255;
#pragma unroll
  for (int wi = 0; wi < 4; ++wi) {
    uint32_t w = words[wi];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
      int e = (int)((w >> (bi << 3)) & 0xFFu);
      if (e > prev_max_e && e < w_min) w_min = e;
    }
  }
  if (w_min == 255) return false;
  int w_lim = w_min + 32;
  int w_max = w_min;
#pragma unroll
  for (int wi = 0; wi < 4; ++wi) {
    uint32_t w = words[wi];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
      int e = (int)((w >> (bi << 3)) & 0xFFu);
      if (e >= w_min && e <= w_lim && e > w_max) w_max = e;
    }
  }
  int s = p12_opt_shift_for_range(w_min, w_max);
  uint32_t out_w[4];
#pragma unroll
  for (int wi = 0; wi < 4; ++wi) {
    uint32_t w = words[wi];
    uint32_t o = 0u;
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
      int e = (int)((w >> (bi << 3)) & 0xFFu);
      if (e >= w_min && e <= w_max) {
        int es = e + s;
        o |= ((uint32_t)es << (bi << 3));
      }
    }
    out_w[wi] = o;
  }
  out_lut = {out_w[0], out_w[1], out_w[2], out_w[3]};
  out_shift = s;
  out_max_e = w_max;
  return true;
}

__device__ __forceinline__ float p12_pow2_f32(int exp_shift) {
  return __uint_as_float((uint32_t)(127 + exp_shift) << 23);
}

// ---- Programmatic Dependent Launch (PDL / griddepcontrol) ----
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void p12_pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void p12_pdl_trigger() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
#else
__device__ __forceinline__ void p12_pdl_wait() {}
__device__ __forceinline__ void p12_pdl_trigger() {}
#endif

template <typename... KArgs, typename... Args>
inline void p12_launch_pdl(
    void (*kern)(KArgs...),
    dim3 grid,
    dim3 block,
    size_t smem,
    cudaStream_t st,
    Args... args) {
  static int8_t dev_ok[64] = {0};  // 0=unknown, 1=enabled, -1=disabled
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
    int8_t ok = dev_ok[dev];
    if (ok == 0) {
      int maj = 0;
      cudaFuncAttributes attr{};
      if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
          maj >= 9 &&
          cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(kern)) == cudaSuccess &&
          attr.binaryVersion >= 90) {
        ok = 1;
      } else {
        ok = -1;
      }
      dev_ok[dev] = ok;
    }
    if (ok > 0) {
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = grid;
      cfg.blockDim = block;
      cfg.dynamicSmemBytes = smem;
      cfg.stream = st;
      cudaLaunchAttribute attr[1];
      attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[0].val.programmaticStreamSerializationAllowed = 1;
      cfg.attrs = attr;
      cfg.numAttrs = 1;
      cudaLaunchKernelEx(&cfg, kern, args...);
      return;
    }
  }
  kern<<<grid, block, smem, st>>>(args...);
}

// Canonical 64-byte P12B expert arena header shared by kt-kernel CPU AVX2 arenas
// and yuzuri GPU arena unpack kernels (FORMAT.md Section 6).
static constexpr uint32_t P12B_MAGIC = 0x42323150u;  // "P12B" little-endian

struct P12BArenaHeader {
  uint32_t magic;        // +0  P12B_MAGIC
  uint32_t version;      // +4
  uint32_t flags;        // +8
  uint32_t rows;         // +12
  uint32_t cols;         // +16
  uint32_t esc_count;    // +20
  uint32_t esc_cap;      // +24
  uint32_t off_sm;       // +28
  uint32_t off_ex;       // +32
  uint32_t off_row_esc;  // +36
  uint32_t off_esc_idx;  // +40
  uint32_t off_esc_val;  // +44
  uint8_t  lut[16];      // +48..63
};
static_assert(sizeof(P12BArenaHeader) == 64, "P12BArenaHeader must be 64 bytes");
static_assert(offsetof(P12BArenaHeader, flags) == 8, "flags offset must be 8");
static_assert(offsetof(P12BArenaHeader, rows) == 12, "rows offset must be 12");
static_assert(offsetof(P12BArenaHeader, cols) == 16, "cols offset must be 16");
static_assert(offsetof(P12BArenaHeader, off_row_esc) == 36, "off_row_esc offset must be 36");
static_assert(offsetof(P12BArenaHeader, lut) == 48, "lut offset must be 48");
