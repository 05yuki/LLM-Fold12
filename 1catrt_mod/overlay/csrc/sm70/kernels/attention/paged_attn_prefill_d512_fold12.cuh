// LLM-Fold12 SM70 D=512 paged prefill attention (extracted overlay).
namespace {
template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(256, 3) void flash_v100_gather_kv_block_d512_kernel(
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens, __half* __restrict__ k_block,
    __half* __restrict__ v_block, int32_t kv_start, int32_t cur_b,
    int32_t cur_b_pad, int32_t kv_head, int32_t num_kv_heads,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t block_size_shift) {
  __shared__ __align__(16) __half s_k[32][264];
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t t_base = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t actual_kv_len = __ldg(seq_lens + 0);

#pragma unroll
  for (int32_t chunk = 0; chunk < 2; ++chunk) {
    const int32_t d_off = chunk * 256;
#pragma unroll
    for (int32_t pass = 0; pass < 4; ++pass) {
      const int32_t r = pass * 8 + warp;
      const int32_t local_t = t_base + r;
      const int32_t kv_pos = kv_start + local_t;
      uint4 k_out = make_uint4(0u, 0u, 0u, 0u);
      uint4 v_out = make_uint4(0u, 0u, 0u, 0u);
      if (local_t < cur_b && kv_pos < actual_kv_len) {
        int32_t lblk = 0, boff = 0;
        kv_pos_to_block_off(kv_pos, block_size, block_size_shift, lblk, boff);
        const int32_t pblk = (lblk >= 0 && lblk < max_blocks_per_seq)
                                 ? __ldg(block_table + lblk) : -1;
        if (pblk >= 0) {
          const int64_t sh =
              (static_cast<int64_t>(pblk) * block_size + boff) * num_kv_heads + kv_head;
          const int64_t elem_off = (sh << 9) + d_off + (lane << 3);
          if constexpr (kCodec == ONECAT_KV_FP16) {
            k_out = __ldcs(reinterpret_cast<const uint4*>(
                static_cast<const __half*>(k_cache) + elem_off));
            v_out = __ldcs(reinterpret_cast<const uint4*>(
                static_cast<const __half*>(v_cache) + elem_off));
          } else {
            constexpr float kScMul =
                (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) ? 128.0f : 256.0f;
            const half2 k_sc2 = __half2half2(__float2half_rn(__ldg(k_scales + sh) * kScMul));
            const half2 v_sc2 = __half2half2(__float2half_rn(__ldg(v_scales + sh) * kScMul));
            const uint2 kr = __ldcs(reinterpret_cast<const uint2*>(
                static_cast<const uint8_t*>(k_cache) + elem_off));
            const uint2 vr = __ldcs(reinterpret_cast<const uint2*>(
                static_cast<const uint8_t*>(v_cache) + elem_off));
            auto cvt_q8 = [](uint32_t w, half2 sc_h2) -> uint2 {
              const uint32_t lo = (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD)
                                      ? int8x2_to_half2_div128(w, 0x4140u)
                                      : e4m3x2_to_half2_div256(w, 0x4140u);
              const uint32_t hi = (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD)
                                      ? int8x2_to_half2_div128(w, 0x4342u)
                                      : e4m3x2_to_half2_div256(w, 0x4342u);
              const half2 h01 = __hmul2(*reinterpret_cast<const half2*>(&lo), sc_h2);
              const half2 h23 = __hmul2(*reinterpret_cast<const half2*>(&hi), sc_h2);
              return make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                *reinterpret_cast<const uint32_t*>(&h23));
            };
            const uint2 k01 = cvt_q8(kr.x, k_sc2), k23 = cvt_q8(kr.y, k_sc2);
            const uint2 v01 = cvt_q8(vr.x, v_sc2), v23 = cvt_q8(vr.y, v_sc2);
            k_out = make_uint4(k01.x, k01.y, k23.x, k23.y);
            v_out = make_uint4(v01.x, v01.y, v23.x, v23.y);
          }
        }
      }
      *reinterpret_cast<uint4*>(&s_k[r][lane << 3]) = k_out;
      if (local_t < cur_b_pad) {
        *reinterpret_cast<uint4*>(v_block + (static_cast<int64_t>(local_t) << 9) +
                                  d_off + (lane << 3)) = v_out;
      }
    }
    __syncthreads();
    if (t_base + lane < cur_b_pad) {
#pragma unroll 4
      for (int32_t d = warp; d < 256; d += 8) {
        k_block[static_cast<int64_t>(d_off + d) * cur_b_pad + t_base + lane] = s_k[lane][d];
      }
    }
    if (chunk == 0) __syncthreads();
  }
}

__global__ __launch_bounds__(256, 4) void flash_v100_extract_q_head_d512_kernel(
    const __half* __restrict__ q, __half* __restrict__ q_h, int32_t q_len,
    int32_t gqa_ratio, int32_t kv_head, int32_t num_q_heads) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (row >= q_len * gqa_ratio) return;
  const int32_t tok = row / gqa_ratio;
  const int32_t qh = kv_head * gqa_ratio + (row - tok * gqa_ratio);
  const int64_t src_base = (static_cast<int64_t>(tok) * num_q_heads + qh) << 9;
  const int64_t dst_base = static_cast<int64_t>(row) << 9;
#pragma unroll
  for (int32_t c = 0; c < 2; ++c) {
    const int32_t off = c * 256 + (lane << 3);
    *reinterpret_cast<uint4*>(q_h + dst_base + off) = load_half8_u4(q + src_base + off);
  }
}

template <bool kFirstBlock>
__global__ __launch_bounds__(256, 4) void flash_v100_o_accum_d512_kernel(
    float* __restrict__ o_acc, const __half* __restrict__ o_part,
    const float* __restrict__ alpha, int32_t num_rows) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (row >= num_rows) return;
  const float a = kFirstBlock ? 0.0f : __ldg(alpha + row);
#pragma unroll
  for (int32_t c = 0; c < 2; ++c) {
    const int64_t off = (static_cast<int64_t>(row) << 9) + c * 256 + (lane << 3);
    const uint4 pv = __ldcs(reinterpret_cast<const uint4*>(o_part + off));
    const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&pv.x));
    const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&pv.y));
    const float2 f45 = __half22float2(*reinterpret_cast<const half2*>(&pv.z));
    const float2 f67 = __half22float2(*reinterpret_cast<const half2*>(&pv.w));
    float4* dst = reinterpret_cast<float4*>(o_acc + off);
    if (kFirstBlock || a == 0.0f) {
      __stcs(dst + 0, make_float4(f01.x, f01.y, f23.x, f23.y));
      __stcs(dst + 1, make_float4(f45.x, f45.y, f67.x, f67.y));
    } else {
      const float4 c0 = __ldcs(dst + 0), c1 = __ldcs(dst + 1);
      __stcs(dst + 0, make_float4(fmaf(c0.x, a, f01.x), fmaf(c0.y, a, f01.y),
                                  fmaf(c0.z, a, f23.x), fmaf(c0.w, a, f23.y)));
      __stcs(dst + 1, make_float4(fmaf(c1.x, a, f45.x), fmaf(c1.y, a, f45.y),
                                  fmaf(c1.z, a, f67.x), fmaf(c1.w, a, f67.y)));
    }
  }
}

__global__ __launch_bounds__(256, 4) void flash_v100_o_epilogue_d512_kernel(
    const float* __restrict__ o_acc, const float* __restrict__ l_acc,
    __half* __restrict__ output, int32_t m_rows, int32_t gqa_ratio,
    int32_t kv_head, int32_t num_q_heads, int32_t num_kv_heads) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (row >= m_rows) return;
  const float l_val = __ldg(l_acc + row);
  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  int64_t dst_row = static_cast<int64_t>(row);
  if (num_kv_heads > 1) {
    const int32_t tok = row / gqa_ratio;
    const int32_t qh = kv_head * gqa_ratio + (row - tok * gqa_ratio);
    dst_row = static_cast<int64_t>(tok) * num_q_heads + qh;
  }
#pragma unroll
  for (int32_t c = 0; c < 2; ++c) {
    const int64_t elem = c * 256 + (lane << 3);
    const int64_t src_off = (static_cast<int64_t>(row) << 9) + elem;
    const float4 o0 = __ldg(reinterpret_cast<const float4*>(o_acc + src_off + 0));
    const float4 o1 = __ldg(reinterpret_cast<const float4*>(o_acc + src_off + 4));
    const half2 h01 = __floats2half2_rn(o0.x * inv_l, o0.y * inv_l);
    const half2 h23 = __floats2half2_rn(o0.z * inv_l, o0.w * inv_l);
    const half2 h45 = __floats2half2_rn(o1.x * inv_l, o1.y * inv_l);
    const half2 h67 = __floats2half2_rn(o1.z * inv_l, o1.w * inv_l);
    store_half8_u4(output + (dst_row << 9) + elem,
                   make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                              *reinterpret_cast<const uint32_t*>(&h23),
                              *reinterpret_cast<const uint32_t*>(&h45),
                              *reinterpret_cast<const uint32_t*>(&h67)));
  }
}

template <OnecatKvCodec kCodec>
OnecatStatus try_cublaslt_prefill_d512(OnecatSession sess,
                                       const OnecatPagedAttnDesc* desc,
                                       int target_dev, cudaStream_t cu_stream,
                                       bool& ran_fast) {
  ran_fast = false;
  if (sess == nullptr || desc->num_seqs != 1 || desc->sliding_window > 0 ||
      desc->workspace == nullptr || desc->workspace_bytes == 0u ||
      desc->max_q_len < 32 || desc->num_tokens < 32 ||
      desc->num_tokens != desc->max_q_len || desc->max_kv_len < 256 ||
      desc->max_kv_len < desc->num_tokens) {
    return ONECAT_OK;
  }
  const int32_t q_len = desc->num_tokens, kv_len = desc->max_kv_len;
  const int32_t gqa_ratio = desc->num_q_heads / desc->num_kv_heads;
  const int32_t m_rows = q_len * gqa_ratio;
  if (m_rows < 64) return ONECAT_OK;
  const int32_t dense_len = desc->is_causal ? (kv_len - q_len) : kv_len;

  const auto align256 = [](size_t n) -> size_t {
    return (n + 255u) & ~static_cast<size_t>(255u);
  };
  const bool need_extract_q =
      (desc->num_kv_heads > 1) || ((reinterpret_cast<uintptr_t>(desc->q) & 15u) != 0u);
  const size_t o_acc_bytes = align256(static_cast<size_t>(m_rows) * 512u * 4u);
  const size_t vec_m_bytes = align256(static_cast<size_t>(m_rows) * 4u);
  const size_t q_h_bytes =
      need_extract_q ? align256(static_cast<size_t>(m_rows) * 512u * 2u) : 0u;
  const size_t fixed_bytes = o_acc_bytes + 3u * vec_m_bytes + q_h_bytes;

  int32_t b_kv = 0, m_tile = 0;
  const int32_t eff_kv_span =
      std::max<int32_t>(dense_len, std::min<int32_t>(q_len, 1024));
  for (int32_t cand : {2048, 1024, 512}) {
    if (cand > 1024 && eff_kv_span <= (cand >> 1)) continue;
    const size_t kv_b = align256(static_cast<size_t>(cand) * 512u * 2u);
    if (fixed_bytes + 2u * kv_b + 1024u > desc->workspace_bytes) continue;
    const size_t rem = desc->workspace_bytes - fixed_bytes - 2u * kv_b - 512u;
    const size_t row_b = static_cast<size_t>(cand + 512) * 2u;
    const int32_t cap = static_cast<int32_t>(
        std::min<size_t>(static_cast<size_t>(m_rows), rem / row_b));
    int32_t chosen_m = 0;
    if (cap >= m_rows) {
      chosen_m = m_rows;
    } else if (cap >= 256) {
      chosen_m = cap & ~255;
    } else if (cap >= 64) {
      chosen_m = cap & ~63;
    } else {
      continue;
    }
    const size_t op_b = align256(static_cast<size_t>(chosen_m) * 512u * 2u);
    const size_t sb_b = align256(static_cast<size_t>(chosen_m) * static_cast<size_t>(cand) * 2u);
    if (fixed_bytes + 2u * kv_b + op_b + sb_b <= desc->workspace_bytes) {
      b_kv = cand; m_tile = chosen_m; break;
    }
  }
  if (b_kv == 0 || m_tile == 0) return ONECAT_OK;

  auto* ws = static_cast<uint8_t*>(desc->workspace);
  size_t off = 0u;
  auto alloc_ws = [&](size_t bytes) -> uint8_t* {
    uint8_t* p = ws + off; off += bytes; return p;
  };
  float* o_acc = reinterpret_cast<float*>(alloc_ws(o_acc_bytes));
  __half* o_part = reinterpret_cast<__half*>(alloc_ws(align256(static_cast<size_t>(m_tile) * 512u * 2u)));
  float* m_acc = reinterpret_cast<float*>(alloc_ws(vec_m_bytes));
  float* l_acc = reinterpret_cast<float*>(alloc_ws(vec_m_bytes));
  float* alpha_buf = reinterpret_cast<float*>(alloc_ws(vec_m_bytes));
  __half* q_h_buf = (q_h_bytes > 0u) ? reinterpret_cast<__half*>(alloc_ws(q_h_bytes)) : nullptr;
  const size_t kv_bytes = align256(static_cast<size_t>(b_kv) * 512u * 2u);
  __half* k_block = reinterpret_cast<__half*>(alloc_ws(kv_bytes));
  __half* v_block = reinterpret_cast<__half*>(alloc_ws(kv_bytes));
  __half* s_block = reinterpret_cast<__half*>(ws + off);

  constexpr float kLog2E = 1.44269504088896340736f;
  const float qk_alpha = desc->softmax_scale * kLog2E;
  const int32_t block_size_shift = compute_pow2_shift(desc->block_size);
  const int32_t b_kv_diag = std::min<int32_t>(b_kv, (q_len >= 1024) ? 1024 : 512);

  auto run_kv_tile = [&](const __half* q_ptr, int32_t kv_head, int32_t kv_start,
                         int32_t cur_b, int32_t m_begin) -> OnecatStatus {
    const bool first_blk = (kv_start == 0);
    const int32_t cur_b_pad = (cur_b + 31) & ~31;
    flash_v100_gather_kv_block_d512_kernel<kCodec><<<
        static_cast<unsigned int>(cur_b_pad >> 5), 256, 0, cu_stream>>>(
        desc->k_cache, desc->v_cache, static_cast<const float*>(desc->k_scales),
        static_cast<const float*>(desc->v_scales), desc->block_table,
        desc->seq_lens, k_block, v_block, kv_start, cur_b, cur_b_pad, kv_head,
        desc->num_kv_heads, desc->max_blocks_per_seq, desc->block_size,
        block_size_shift);

    for (int32_t m_start = m_begin; m_start < m_rows; m_start += m_tile) {
      const int32_t cur_m = std::min<int32_t>(m_tile, m_rows - m_start);
      const __half* q_tile_ptr = q_ptr + static_cast<size_t>(m_start) * 512u;
      OnecatStatus st = attn_cublaslt_gemm_f16_f32acc(
          sess, target_dev, CUBLAS_OP_N, CUBLAS_OP_N, cur_b_pad, cur_m, 512,
          qk_alpha, k_block, cur_b_pad, q_tile_ptr, 512, s_block, cur_b_pad, cu_stream);
      if (st != ONECAT_OK) return st;

      const int32_t qi_min = m_start / gqa_ratio;
      const bool full_interior =
          (cur_b == cur_b_pad) &&
          (!desc->is_causal || (kv_start + cur_b <= dense_len + qi_min + 1));
      launch_online_softmax_d256(
          s_block, m_acc + m_start, l_acc + m_start, alpha_buf + m_start,
          desc->seq_lens, desc->query_start_loc, cur_m, m_start, gqa_ratio,
          kv_start, cur_b, cur_b_pad, desc->is_causal, first_blk, full_interior,
          cu_stream);

      st = attn_cublaslt_gemm_f16_f32acc(
          sess, target_dev, CUBLAS_OP_N, CUBLAS_OP_N, 512, cur_m, cur_b_pad,
          1.0f, v_block, 512, s_block, cur_b_pad, o_part, 512, cu_stream);
      if (st != ONECAT_OK) return st;

      float* o_acc_tile = o_acc + static_cast<size_t>(m_start) * 512u;
      const unsigned int o_grid = static_cast<unsigned int>((cur_m + 7) / 8);
      if (first_blk) {
        flash_v100_o_accum_d512_kernel<true><<<o_grid, 256, 0, cu_stream>>>(
            o_acc_tile, o_part, alpha_buf + m_start, cur_m);
      } else {
        flash_v100_o_accum_d512_kernel<false><<<o_grid, 256, 0, cu_stream>>>(
            o_acc_tile, o_part, alpha_buf + m_start, cur_m);
      }
    }
    return ONECAT_OK;
  };

  for (int32_t kv_head = 0; kv_head < desc->num_kv_heads; ++kv_head) {
    const __half* q_ptr = static_cast<const __half*>(desc->q);
    if (need_extract_q) {
      flash_v100_extract_q_head_d512_kernel<<<
          static_cast<unsigned int>((m_rows + 7) / 8), 256, 0, cu_stream>>>(
          static_cast<const __half*>(desc->q), q_h_buf, q_len, gqa_ratio,
          kv_head, desc->num_q_heads);
      q_ptr = q_h_buf;
    }
    for (int32_t kv_start = 0; kv_start < dense_len; kv_start += b_kv) {
      const int32_t cur_b = std::min<int32_t>(b_kv, dense_len - kv_start);
      OnecatStatus st = run_kv_tile(q_ptr, kv_head, kv_start, cur_b, 0);
      if (st != ONECAT_OK) return st;
    }
    if (desc->is_causal && dense_len < kv_len) {
      const int32_t diag_len = kv_len - dense_len;
      for (int32_t diag_off = 0; diag_off < diag_len; diag_off += b_kv_diag) {
        const int32_t cur_b = std::min<int32_t>(b_kv_diag, diag_len - diag_off);
        const int32_t m_begin = std::min<int32_t>(m_rows, diag_off * gqa_ratio);
        if (m_begin >= m_rows) break;
        OnecatStatus st =
            run_kv_tile(q_ptr, kv_head, dense_len + diag_off, cur_b, m_begin);
        if (st != ONECAT_OK) return st;
      }
    }
    flash_v100_o_epilogue_d512_kernel<<<
        static_cast<unsigned int>((m_rows + 7) / 8), 256, 0, cu_stream>>>(
        o_acc, l_acc, static_cast<__half*>(desc->output), m_rows, gqa_ratio,
        kv_head, desc->num_q_heads, desc->num_kv_heads);
  }
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_paged_attention(prefill_d512_cublaslt)");
  if (st != ONECAT_OK) return st;
  ran_fast = true;
  return ONECAT_OK;
}
}

namespace onecat::paged_attn_detail {

}  // namespace

namespace onecat::paged_attn_detail {
OnecatStatus try_launch_paged_prefill_d512(OnecatSession sess, const OnecatPagedAttnDesc* desc,
                                           int cur_dev, cudaStream_t cu_stream, bool& handled) {
  handled = false;
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16: return try_cublaslt_prefill_d512<ONECAT_KV_FP16>(sess, desc, cur_dev, cu_stream, handled);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD: return try_cublaslt_prefill_d512<ONECAT_KV_INT8_PER_TOKEN_HEAD>(sess, desc, cur_dev, cu_stream, handled);
    case ONECAT_KV_FP8_E4M3: return try_cublaslt_prefill_d512<ONECAT_KV_FP8_E4M3>(sess, desc, cur_dev, cu_stream, handled);
    default: return ONECAT_OK;
  }
}

}  // namespace onecat::paged_attn_detail
