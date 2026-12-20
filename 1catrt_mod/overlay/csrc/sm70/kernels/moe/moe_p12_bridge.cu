// SPDX-License-Identifier: Apache-2.0
// LLM-Fold12 / 1CatRT MOD — Direct single-source include of LLM-Fold12/csrc/p12_moe.cu
// Shares lib1cat_sm70.so CUDA runtime/context cleanly for CUDA Graph capture.
// Decode (M < 32 or graph capture): p12_moe_fwd_grouped_h16
// Prefill (M >= 32, non-capture, H%16==0, N%16==0): SM70 WMMA Tensor Core p12_moe_prefill_wmma_h16_ex

#include "onecat/ops_moe.h"
#include "onecat/runtime.h"
#include "../common/sm70_common.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#include "p12_moe_kernel.cuh"

extern "C" void onecat_p12_scale_expert_weights(
    const int32_t* expert_ids,
    const float* expert_weights,
    const float* per_expert_scale,
    float* out_weights,
    int32_t count,
    cudaStream_t stream);

namespace {
static inline size_t align256(size_t n) {
  return (n + 255u) & ~size_t(255u);
}

// Single-block GPU grouping + 128-token WMMA tile list builder for E <= 1024.
__global__ void k_bridge_moe_group_and_tiles(
    const int32_t* __restrict__ topk_ids,
    int n_pairs,
    int E,
    int max_tiles_bound,
    int32_t* __restrict__ order,
    int32_t* __restrict__ tile_e,
    int32_t* __restrict__ tile_st,
    int32_t* __restrict__ tile_cnt,
    int32_t* __restrict__ d_num_tiles) {
  __shared__ int32_t s_cnt[1024];
  __shared__ int32_t s_off[1024];
  __shared__ int32_t s_nt;
  for (int e = threadIdx.x; e < E; e += blockDim.x) s_cnt[e] = 0;
  __syncthreads();

  for (int i = threadIdx.x; i < n_pairs; i += blockDim.x) {
    int e = topk_ids[i];
    if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    int acc = 0;
    int nt = 0;
    for (int e = 0; e < E; ++e) {
      int c = s_cnt[e];
      s_off[e] = acc;
      if (c > 0) {
        int st = acc;
        int rem = c;
        while (rem > 0) {
          int ch = (rem > 128) ? 128 : rem;
          tile_e[nt] = e;
          tile_st[nt] = st;
          tile_cnt[nt] = ch;
          ++nt;
          st += ch;
          rem -= ch;
        }
        acc += c;
      }
    }
    s_nt = nt;
    *d_num_tiles = nt;
  }
  __syncthreads();

  const int nt = s_nt;
  for (int t = nt + threadIdx.x; t < max_tiles_bound; t += blockDim.x) {
    tile_cnt[t] = 0;
  }
  for (int i = threadIdx.x; i < n_pairs; i += blockDim.x) {
    int e = topk_ids[i];
    if (e >= 0 && e < E) {
      int pos = atomicAdd(&s_off[e], 1);
      order[pos] = i;
    }
  }
}

__global__ void k_bridge_gather_x_h16(
    const __half* __restrict__ x,
    const int32_t* __restrict__ order,
    __half* __restrict__ x_sorted,
    int n_pairs,
    int H,
    int top_k) {
  int pos = blockIdx.y;
  if (pos >= n_pairs) return;
  int tok = order[pos] / top_k;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int H2 = H >> 1;
  if (idx < H2) {
    reinterpret_cast<const half2*>(x + (size_t)tok * H)[idx];
    reinterpret_cast<half2*>(x_sorted + (size_t)pos * H)[idx] =
        reinterpret_cast<const half2*>(x + (size_t)tok * H)[idx];
  }
}
}  // namespace

extern "C" OnecatStatus onecat_moe_p12_forward(
    OnecatSession sess,
    const OnecatMoeP12Desc* desc,
    OnecatStream stream) {
  if (!desc || !desc->hidden_states || !desc->output || !desc->w13_sm || !desc->w2_sm) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;

  const int M = desc->num_tokens;
  const int E = desc->num_experts;
  const int H = desc->hidden_size;
  const int N = desc->intermediate_size;
  const int top_k = desc->top_k;
  // p12_moe.cu: act_type == 0 -> GeGLU (gelu_tanh), act_type != 0 -> SwiGLU (silu)
  const int act_type = (desc->activation == ONECAT_MOE_ACT_GEGLU) ? 0 : 1;
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) return ONECAT_ERR_CUDA;
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  auto* ws_base = static_cast<uint8_t*>(desc->workspace);
  const auto* x_base = static_cast<const uint8_t*>(desc->hidden_states);
  auto* y_base = static_cast<uint8_t*>(desc->output);

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(cu_stream, &cap_status);
  static const bool wmma_env_on = []() {
    const char* v = std::getenv("ONECAT_P12_MOE_WMMA");
    return !(v && v[0] == '0' && v[1] == '\0');
  }();
  const bool can_wmma = wmma_env_on
      && (cap_status == cudaStreamCaptureStatusNone)
      && (M >= 32)
      && (E > 0 && E <= 1024)
      && ((H & 15) == 0)
      && ((N & 15) == 0);

  if (can_wmma) {
    // Workspace per pair: x_sorted (2H) + y_sorted (2H) + act_sorted (2N) + order/inv (8B) + scaled_w (4B)
    // Plus tile arrays: max_tiles <= n_pairs + E -> 3 * (n_pairs + E) * 4 + 256
    const size_t fixed_ovh = align256((size_t)E * 12u + 1024u) + 4096u;
    const size_t per_tok = (size_t)top_k * ((size_t)H * 4u + (size_t)N * 2u + 24u);
    if (desc->workspace_bytes > fixed_ovh + per_tok * 32u) {
      int chunk_m = (int)((desc->workspace_bytes - fixed_ovh) / per_tok);
      if (chunk_m > M) chunk_m = M;
      if (chunk_m > 512) chunk_m = 512;
      if (chunk_m >= 32) {
        for (int m0 = 0; m0 < M; m0 += chunk_m) {
          const int cm = (m0 + chunk_m <= M) ? chunk_m : (M - m0);
          const int n_pairs = cm * top_k;
          const int max_tiles = n_pairs + E;
          size_t off = 0;

          const float* w_ptr = desc->expert_weights + (size_t)m0 * top_k;
          if (desc->per_expert_scale != nullptr) {
            float* scaled_w = reinterpret_cast<float*>(ws_base + off);
            off = align256(off + (size_t)n_pairs * sizeof(float));
            onecat_p12_scale_expert_weights(
                desc->expert_ids + (size_t)m0 * top_k,
                w_ptr,
                desc->per_expert_scale,
                scaled_w,
                n_pairs,
                cu_stream);
            w_ptr = scaled_w;
          }

          int32_t* order = reinterpret_cast<int32_t*>(ws_base + off);
          off = align256(off + (size_t)n_pairs * sizeof(int32_t));
          int32_t* inv_order = reinterpret_cast<int32_t*>(ws_base + off);
          off = align256(off + (size_t)n_pairs * sizeof(int32_t));
          int32_t* tile_e = reinterpret_cast<int32_t*>(ws_base + off);
          off = align256(off + (size_t)max_tiles * sizeof(int32_t));
          int32_t* tile_st = reinterpret_cast<int32_t*>(ws_base + off);
          off = align256(off + (size_t)max_tiles * sizeof(int32_t));
          int32_t* tile_cnt = reinterpret_cast<int32_t*>(ws_base + off);
          off = align256(off + (size_t)max_tiles * sizeof(int32_t));
          int32_t* d_num_tiles = reinterpret_cast<int32_t*>(ws_base + off);
          off = align256(off + 256u);

          __half* x_sorted = reinterpret_cast<__half*>(ws_base + off);
          off = align256(off + (size_t)n_pairs * (size_t)H * sizeof(__half));
          __half* y_sorted = reinterpret_cast<__half*>(ws_base + off);
          off = align256(off + (size_t)n_pairs * (size_t)H * sizeof(__half));
          __half* act_sorted = reinterpret_cast<__half*>(ws_base + off);

          const int tile_ub = E + (n_pairs / 128);
          const int max_tiles_bound = (n_pairs < tile_ub) ? n_pairs : tile_ub;
          k_bridge_moe_group_and_tiles<<<1, 256, 0, cu_stream>>>(
              desc->expert_ids + (size_t)m0 * top_k,
              n_pairs, E, max_tiles_bound, order, tile_e, tile_st, tile_cnt, d_num_tiles);

          int H2 = H >> 1;
          k_bridge_gather_x_h16<<<dim3((unsigned)((H2 + 255) / 256), (unsigned)n_pairs), 256, 0, cu_stream>>>(
              reinterpret_cast<const __half*>(x_base + (size_t)m0 * (size_t)H * 2u),
              order, x_sorted, n_pairs, H, top_k);

          p12_moe_prefill_wmma_h16(
              desc->w13_sm, desc->w13_ex, desc->w13_rowptr, desc->w13_ecol, desc->w13_eval, desc->w13_luts,
              desc->w2_sm, desc->w2_ex, desc->w2_rowptr, desc->w2_ecol, desc->w2_eval, desc->w2_luts,
              x_sorted, act_sorted, y_sorted,
              tile_e, tile_st, tile_cnt,
              max_tiles_bound, H, N, act_type, (void*)cu_stream);
          p12_moe_gather_reduce_h16(
              y_sorted, order, inv_order, w_ptr,
              y_base + (size_t)m0 * (size_t)H * 2u,
              cm, H, top_k, (void*)cu_stream);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
          std::fprintf(stderr, "[LLM-Fold12 MOD] p12_moe_prefill_wmma CUDA error: %s\n", cudaGetErrorString(err));
          return ONECAT_ERR_CUDA;
        }
        return ONECAT_OK;
      }
    }
  }

  const size_t fixed_overhead = align256((size_t)(2 * E + 16) * 4u) + 1024u;
  const size_t per_tok = (size_t)top_k * ((size_t)N * 2u + (size_t)H * 4u + 16u);
  int chunk_m = M;
  if (desc->workspace_bytes > fixed_overhead && per_tok > 0) {
    size_t max_m = (desc->workspace_bytes - fixed_overhead) / per_tok;
    if (max_m < 1) max_m = 1;
    if ((size_t)chunk_m > max_m) chunk_m = (int)max_m;
    if (chunk_m > 256) chunk_m = 256;
  } else {
    chunk_m = 1;
  }

  for (int m0 = 0; m0 < M; m0 += chunk_m) {
    const int cm = (m0 + chunk_m <= M) ? chunk_m : (M - m0);
    const int n_pairs = cm * top_k;
    const int max_u = (E < n_pairs) ? E : n_pairs;

    size_t off = 0;
    const float* w_ptr = desc->expert_weights + (size_t)m0 * top_k;
    if (desc->per_expert_scale != nullptr) {
      float* scaled_w = reinterpret_cast<float*>(ws_base + off);
      off = align256(off + (size_t)n_pairs * sizeof(float));
      onecat_p12_scale_expert_weights(
          desc->expert_ids + (size_t)m0 * top_k,
          w_ptr,
          desc->per_expert_scale,
          scaled_w,
          n_pairs,
          cu_stream);
      w_ptr = scaled_w;
    }

    void* mid = ws_base + off;
    off = align256(off + (size_t)n_pairs * (size_t)N * 2u);

    const bool use_grouped = (cm >= 2) && (E <= 1024)
        && (((size_t)N * (size_t)H >= 900000u) || ((size_t)cm * (size_t)top_k * 4u >= (size_t)E * 3u));
    void* ws_i32 = nullptr;
    void* pair_out = nullptr;
    if (use_grouped) {
      const size_t ws_i32_bytes = align256((size_t)(2 * max_u + 1 + n_pairs + 4) * sizeof(int32_t));
      const size_t pair_out_bytes = align256((size_t)n_pairs * (size_t)H * sizeof(float));
      if (off + ws_i32_bytes + pair_out_bytes <= desc->workspace_bytes) {
        ws_i32 = ws_base + off;
        off += ws_i32_bytes;
        pair_out = ws_base + off;
      }
    }

    if (ws_i32 != nullptr && pair_out != nullptr) {
      p12_moe_fwd_grouped_h16(
          desc->w13_sm, desc->w13_ex, desc->w13_rowptr, desc->w13_ecol, desc->w13_eval, desc->w13_luts,
          desc->w2_sm, desc->w2_ex, desc->w2_rowptr, desc->w2_ecol, desc->w2_eval, desc->w2_luts,
          x_base + (size_t)m0 * (size_t)H * 2u,
          desc->expert_ids + (size_t)m0 * top_k,
          w_ptr,
          mid,
          y_base + (size_t)m0 * (size_t)H * 2u,
          ws_i32,
          pair_out,
          cm, E, H, N, top_k, act_type,
          (void*)cu_stream);
    } else {
      p12_moe_fwd_h16(
          desc->w13_sm, desc->w13_ex, desc->w13_rowptr, desc->w13_ecol, desc->w13_eval, desc->w13_luts,
          desc->w2_sm, desc->w2_ex, desc->w2_rowptr, desc->w2_ecol, desc->w2_eval, desc->w2_luts,
          x_base + (size_t)m0 * (size_t)H * 2u,
          desc->expert_ids + (size_t)m0 * top_k,
          w_ptr,
          mid,
          y_base + (size_t)m0 * (size_t)H * 2u,
          cm, E, H, N, top_k, act_type,
          (void*)cu_stream);
    }
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "[LLM-Fold12 MOD] p12_moe_fwd_grouped_h16 CUDA error: %s\n", cudaGetErrorString(err));
    return ONECAT_ERR_CUDA;
  }
  return ONECAT_OK;
}
