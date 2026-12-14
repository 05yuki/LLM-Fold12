// SPDX-License-Identifier: Apache-2.0
// p12_lora.cu: Bit-exact BF16 lossless p12-lut LoRA shrink & expand-add CUDA kernels
// for low-batch (M <= 8) decode CUDA graphs with mixed LoRA ON/OFF per-token routing.
#include "p12_common.cuh"
#include <stdint.h>

namespace {

__device__ __forceinline__ float lora_bf16_to_f32(uint16_t u) {
  return __uint_as_float((uint32_t)u << 16);
}

__device__ __forceinline__ uint16_t lora_f32_to_bf16_rn(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float lora_reduce_block(float acc, float* sh) {
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  if (lane == 0) sh[warp] = acc;
  __syncthreads();
  float total = 0.f;
  if (threadIdx.x == 0) {
    int nwarps = blockDim.x >> 5;
    for (int i = 0; i < nwarps; i++) total += sh[i];
  }
  return total;
}

// Shrink: y_mid[m, r] = dot(x[m, :], A[slot, r, :]) in FP32.
// Grid: (rows_a, M), Block: 256 threads.
// A is packed in canonical p12-lut format:
//   a_sm: [S, rows_a, K] uint8
//   a_ex: [S, rows_a, K/2] uint8
//   a_lut: [S, 2] int64 (lut_lo, lut_hi)
//   a_rowptr: [S, rows_a + 1] int32 (optional; nullptr if no escapes)
//   a_ecol: [S, max_esc] int32
//   a_eval: [S, max_esc] float32
__global__ void __launch_bounds__(256, 4) k_p12_lora_shrink_bf16(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ a_sm,
    const uint8_t* __restrict__ a_ex,
    const int64_t* __restrict__ a_lut,
    const int* __restrict__ a_rowptr,
    const int* __restrict__ a_ecol,
    const float* __restrict__ a_eval,
    const int* __restrict__ weight_indices,
    const int* __restrict__ lora_ranks,
    float* __restrict__ y_mid,
    int rows_a,
    int K,
    int max_r,
    int max_esc) {
  const int r = blockIdx.x;
  const int m = blockIdx.y;
  const int slot = weight_indices[m];
  if (slot < 0) return;
  const int rank = lora_ranks[slot];
  if (rank <= 0 || (r % max_r) >= rank) return;

  const P12Lut4 lut = p12_make_lut4((uint64_t)a_lut[(size_t)slot * 2], (uint64_t)a_lut[(size_t)slot * 2 + 1]);
  const size_t row_idx = (size_t)slot * rows_a + r;
  const uint8_t* sm_row = a_sm + row_idx * K;
  const uint8_t* ex_row = a_ex + row_idx * (K >> 1);
  const uint16_t* x_row = x + (size_t)m * K;

  float acc = 0.f;
  // Vectorized 16-element path (K is always a multiple of 16 in transformer projections).
  if ((K & 15) == 0 && (((uintptr_t)sm_row & 15) == 0) && (((uintptr_t)ex_row & 7) == 0) &&
      (((uintptr_t)x_row & 15) == 0)) {
    const uint4* sm4 = (const uint4*)sm_row;
    const uint2* ex2 = (const uint2*)ex_row;
    const uint4* x4 = (const uint4*)x_row;
    const int n16 = K >> 4;
    for (int q = threadIdx.x; q < n16; q += blockDim.x) {
      const uint4 v4 = __ldg(sm4 + q);
      const uint2 c2 = __ldg(ex2 + q);
      const uint4 xa = __ldg(x4 + (q << 1));
      const uint4 xb = __ldg(x4 + (q << 1) + 1);
      float w0, w1, w2, w3;

      p12_decode4_f32(v4.x, c2.x & 0xFFFFu, lut, w0, w1, w2, w3);
      acc = fmaf(w0, lora_bf16_to_f32(xa.x & 0xFFFFu), acc);
      acc = fmaf(w1, lora_bf16_to_f32(xa.x >> 16), acc);
      acc = fmaf(w2, lora_bf16_to_f32(xa.y & 0xFFFFu), acc);
      acc = fmaf(w3, lora_bf16_to_f32(xa.y >> 16), acc);

      p12_decode4_f32(v4.y, c2.x >> 16, lut, w0, w1, w2, w3);
      acc = fmaf(w0, lora_bf16_to_f32(xa.z & 0xFFFFu), acc);
      acc = fmaf(w1, lora_bf16_to_f32(xa.z >> 16), acc);
      acc = fmaf(w2, lora_bf16_to_f32(xa.w & 0xFFFFu), acc);
      acc = fmaf(w3, lora_bf16_to_f32(xa.w >> 16), acc);

      p12_decode4_f32(v4.z, c2.y & 0xFFFFu, lut, w0, w1, w2, w3);
      acc = fmaf(w0, lora_bf16_to_f32(xb.x & 0xFFFFu), acc);
      acc = fmaf(w1, lora_bf16_to_f32(xb.x >> 16), acc);
      acc = fmaf(w2, lora_bf16_to_f32(xb.y & 0xFFFFu), acc);
      acc = fmaf(w3, lora_bf16_to_f32(xb.y >> 16), acc);

      p12_decode4_f32(v4.w, c2.y >> 16, lut, w0, w1, w2, w3);
      acc = fmaf(w0, lora_bf16_to_f32(xb.z & 0xFFFFu), acc);
      acc = fmaf(w1, lora_bf16_to_f32(xb.z >> 16), acc);
      acc = fmaf(w2, lora_bf16_to_f32(xb.w & 0xFFFFu), acc);
      acc = fmaf(w3, lora_bf16_to_f32(xb.w >> 16), acc);
    }
  } else {
    const uint32_t* sm1 = (const uint32_t*)sm_row;
    const uint16_t* ex1 = (const uint16_t*)ex_row;
    const uint2* x2 = (const uint2*)x_row;
    const int n4 = K >> 2;
    for (int q = threadIdx.x; q < n4; q += blockDim.x) {
      const uint32_t v = __ldg(sm1 + q);
      const uint32_t c = __ldg(ex1 + q);
      const uint2 xv = __ldg(x2 + q);
      float w0, w1, w2, w3;
      p12_decode4_f32(v, c, lut, w0, w1, w2, w3);
      acc = fmaf(w0, lora_bf16_to_f32(xv.x & 0xFFFFu), acc);
      acc = fmaf(w1, lora_bf16_to_f32(xv.x >> 16), acc);
      acc = fmaf(w2, lora_bf16_to_f32(xv.y & 0xFFFFu), acc);
      acc = fmaf(w3, lora_bf16_to_f32(xv.y >> 16), acc);
    }
  }

  __shared__ float sh[8];
  float total = lora_reduce_block(acc, sh);
  if (threadIdx.x == 0) {
    if (a_rowptr != nullptr && max_esc > 0) {
      const int* rp = a_rowptr + (size_t)slot * (rows_a + 1);
      const int* ec = a_ecol + (size_t)slot * max_esc;
      const float* ev = a_eval + (size_t)slot * max_esc;
      for (int i = rp[r]; i < rp[r + 1]; i++) {
        total = fmaf(ev[i], lora_bf16_to_f32(x_row[ec[i]]), total);
      }
    }
    y_mid[(size_t)m * rows_a + r] = total;
  }
  p12_pdl_trigger();
}

// Expand + Add in-place: base_out[m, col] += scaling * dot(y_mid[m, slice*max_r : +rank], B_T[slot, :rank, col]).
// B is stored transposed as B_T [S, max_r, N] so 32 threads in a warp read 128 consecutive columns coalesced!
// Grid: (cdiv(N / 4, 32), M), Block: 32 threads (1 warp per block; 1 thread computes 4 consecutive output cols).
// Supports n_slices=1 (first_output_dim == 0) and n_slices=2 (first_output_dim > 0, multiple of 4).
__global__ void __launch_bounds__(32, 16) k_p12_lora_expand_add_bf16(
    const float* __restrict__ y_mid,
    const uint8_t* __restrict__ b_sm,
    const uint8_t* __restrict__ b_ex,
    const int64_t* __restrict__ b_lut,
    const int* __restrict__ b_colptr,
    const int* __restrict__ b_ek,
    const float* __restrict__ b_eval,
    const int* __restrict__ weight_indices,
    const int* __restrict__ lora_ranks,
    const float* __restrict__ scalings,
    uint16_t* __restrict__ base_out,
    int N,
    int rows_a,
    int max_r,
    int first_output_dim,
    int max_esc) {
  const int m = blockIdx.y;
  const int slot = weight_indices[m];
  if (slot < 0) return;
  const int rank = lora_ranks[slot];
  if (rank <= 0) return;

  const int q = blockIdx.x * 32 + threadIdx.x;
  const int col0 = q << 2;
  if (col0 >= N) return;

  const float scale = scalings[slot];
  const int slice = (first_output_dim > 0 && col0 >= first_output_dim) ? 1 : 0;
  const float* ym = y_mid + (size_t)m * rows_a + (size_t)slice * max_r;
  const P12Lut4 lut = p12_make_lut4((uint64_t)b_lut[(size_t)slot * 2], (uint64_t)b_lut[(size_t)slot * 2 + 1]);

  const size_t slot_sm_base = (size_t)slot * max_r * N;
  const size_t slot_ex_base = (size_t)slot * max_r * (N >> 1);
  const int n4 = N >> 2;

  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  p12_pdl_wait();
  for (int k = 0; k < rank; k++) {
    const float yk = ym[k];
    const uint32_t v = __ldg(((const uint32_t*)(b_sm + slot_sm_base)) + (size_t)k * n4 + q);
    const uint32_t c = __ldg(((const uint16_t*)(b_ex + slot_ex_base)) + (size_t)k * n4 + q);
    float w0, w1, w2, w3;
    p12_decode4_f32(v, c, lut, w0, w1, w2, w3);
    a0 = fmaf(yk, w0, a0);
    a1 = fmaf(yk, w1, a1);
    a2 = fmaf(yk, w2, a2);
    a3 = fmaf(yk, w3, a3);
  }

  if (b_colptr != nullptr && max_esc > 0) {
    const int* cp = b_colptr + (size_t)slot * (N + 1);
    const int* ek = b_ek + (size_t)slot * max_esc;
    const float* ev = b_eval + (size_t)slot * max_esc;
    int e0 = cp[col0], e1 = cp[col0 + 1], e2 = cp[col0 + 2], e3 = cp[col0 + 3], e4 = cp[col0 + 4];
    for (int i = e0; i < e1; i++) {
      int k = ek[i];
      if (k < rank) a0 = fmaf(ym[k], ev[i], a0);
    }
    for (int i = e1; i < e2; i++) {
      int k = ek[i];
      if (k < rank) a1 = fmaf(ym[k], ev[i], a1);
    }
    for (int i = e2; i < e3; i++) {
      int k = ek[i];
      if (k < rank) a2 = fmaf(ym[k], ev[i], a2);
    }
    for (int i = e3; i < e4; i++) {
      int k = ek[i];
      if (k < rank) a3 = fmaf(ym[k], ev[i], a3);
    }
  }

  uint2* out2 = (uint2*)(base_out + (size_t)m * N + col0);
  uint2 cur = *out2;
  uint16_t o0 = lora_f32_to_bf16_rn(lora_bf16_to_f32(cur.x & 0xFFFFu) + a0 * scale);
  uint16_t o1 = lora_f32_to_bf16_rn(lora_bf16_to_f32(cur.x >> 16) + a1 * scale);
  uint16_t o2 = lora_f32_to_bf16_rn(lora_bf16_to_f32(cur.y & 0xFFFFu) + a2 * scale);
  uint16_t o3 = lora_f32_to_bf16_rn(lora_bf16_to_f32(cur.y >> 16) + a3 * scale);
  *out2 = make_uint2((uint32_t)o0 | ((uint32_t)o1 << 16), (uint32_t)o2 | ((uint32_t)o3 << 16));
}

}  // namespace

extern "C" {

void p12_lora_shrink_bf16(
    const void* x,
    const void* a_sm,
    const void* a_ex,
    const void* a_lut,
    const void* a_rowptr,
    const void* a_ecol,
    const void* a_eval,
    const void* weight_indices,
    const void* lora_ranks,
    void* y_mid,
    int M,
    int rows_a,
    int K,
    int max_r,
    int max_esc,
    void* stream) {
  if (M <= 0 || rows_a <= 0 || K <= 0) return;
  dim3 grid((unsigned)rows_a, (unsigned)M);
  p12_launch_pdl(
      k_p12_lora_shrink_bf16,
      grid,
      256,
      0,
      (cudaStream_t)stream,
      (const uint16_t*)x,
      (const uint8_t*)a_sm,
      (const uint8_t*)a_ex,
      (const int64_t*)a_lut,
      (const int*)a_rowptr,
      (const int*)a_ecol,
      (const float*)a_eval,
      (const int*)weight_indices,
      (const int*)lora_ranks,
      (float*)y_mid,
      rows_a,
      K,
      max_r,
      max_esc);
}

void p12_lora_expand_add_bf16(
    const void* y_mid,
    const void* b_sm,
    const void* b_ex,
    const void* b_lut,
    const void* b_colptr,
    const void* b_ek,
    const void* b_eval,
    const void* weight_indices,
    const void* lora_ranks,
    const void* scalings,
    void* base_out,
    int M,
    int N,
    int rows_a,
    int max_r,
    int first_output_dim,
    int max_esc,
    void* stream) {
  if (M <= 0 || N <= 0) return;
  const unsigned n4 = (unsigned)(N >> 2);
  dim3 grid((n4 + 31u) / 32u, (unsigned)M);
  p12_launch_pdl(
      k_p12_lora_expand_add_bf16,
      grid,
      32,
      0,
      (cudaStream_t)stream,
      (const float*)y_mid,
      (const uint8_t*)b_sm,
      (const uint8_t*)b_ex,
      (const int64_t*)b_lut,
      (const int*)b_colptr,
      (const int*)b_ek,
      (const float*)b_eval,
      (const int*)weight_indices,
      (const int*)lora_ranks,
      (const float*)scalings,
      (uint16_t*)base_out,
      N,
      rows_a,
      max_r,
      first_output_dim,
      max_esc);
}

}  // extern "C"
