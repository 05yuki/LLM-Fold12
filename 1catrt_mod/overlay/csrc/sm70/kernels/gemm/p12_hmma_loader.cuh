// LLM-Fold12 SM70 P12 TileBLoader specialization (extracted overlay).
struct P12Tag {};

// Row-major P12 lossless 12-bit BF16 loader (sm in codes, ex in scales, exp_lut in zeros).
// Loads 128 rows x 64 halves via 4 passes x 8 rows/warp (4 lanes/row = 8 elems/lane -> STS.128).
template <>
struct TileBLoader<P12Tag> {
  const uint2* sm_base;
  const uint32_t* ex_base;
  uint32_t lut0, lut1, lut2, lut3;
  int32_t k_u2;
  int32_t kh;
  int32_t row0_smem;
  int32_t off_even;
  int32_t off_odd;
  bool active;
  uint2 sm0, sm1, sm2, sm3;
  uint32_t ex0, ex1, ex2, ex3;

  __device__ __forceinline__ void init(const ResolvedWeightTile& wt_info,
                                       int32_t wt, int32_t kh_arg, int32_t lane,
                                       int32_t k, int32_t k64_begin,
                                       int32_t /*block_n*/,
                                       int32_t /*block_k*/,
                                       int32_t /*zp_mode*/) {
    active = wt_info.valid;
    kh = kh_arg;
    const int32_t r_in_8 = lane >> 2;  // 0..7
    const int32_t c8 = lane & 3;       // 0..3
    row0_smem = wt * 32 + r_in_8;
    const int32_t sw0 = swiz32(row0_smem);
    off_even = (c8 ^ sw0) * 8;
    off_odd = (c8 ^ (sw0 ^ 2)) * 8;
    k_u2 = k >> 3;
    if (active) {
      const int32_t row0 = wt_info.local_row0 + r_in_8;
      const size_t off = static_cast<size_t>(row0) * k_u2 + k64_begin * 8 + kh * 4 + c8;
      sm_base = reinterpret_cast<const uint2*>(wt_info.codes) + off;
      ex_base = reinterpret_cast<const uint32_t*>(wt_info.scales) + off;
      const uint4 lv = __ldg(reinterpret_cast<const uint4*>(wt_info.zeros));
      lut0 = lv.x; lut1 = lv.y; lut2 = lv.z; lut3 = lv.w;
    } else {
      sm_base = nullptr;
      ex_base = nullptr;
      lut0 = lut1 = lut2 = lut3 = 0u;
    }
    sm0 = sm1 = sm2 = sm3 = make_uint2(0u, 0u);
    ex0 = ex1 = ex2 = ex3 = 0u;
  }

  __device__ __forceinline__ void prefetch(int32_t ks, int32_t /*k64_abs*/,
                                           int32_t /*kh*/, int32_t /*bk*/) {
    if (active) {
      const uint2* ps = sm_base + static_cast<size_t>(ks) * 8u;
      const uint32_t* pe = ex_base + static_cast<size_t>(ks) * 8u;
      sm0 = __ldg(ps);
      sm1 = __ldg(ps + static_cast<size_t>(k_u2) * 8u);
      sm2 = __ldg(ps + static_cast<size_t>(k_u2) * 16u);
      sm3 = __ldg(ps + static_cast<size_t>(k_u2) * 24u);
      ex0 = __ldg(pe);
      ex1 = __ldg(pe + static_cast<size_t>(k_u2) * 8u);
      ex2 = __ldg(pe + static_cast<size_t>(k_u2) * 16u);
      ex3 = __ldg(pe + static_cast<size_t>(k_u2) * 24u);
    }
  }

  __device__ __forceinline__ uint4 decode8(uint2 sm2_v, uint32_t ex_v) const {
    auto dec4 = [&](uint32_t sm4, uint32_t c4, half2& h01, half2& h23) {
      const uint32_t sel = c4 & 0x7777u;
      const uint32_t e_lo = __byte_perm(lut0, lut1, sel);
      const uint32_t e_hi = __byte_perm(lut2, lut3, sel);
      const uint32_t m = __byte_perm(0u, 0xFFFFFFFFu, (c4 >> 1) & 0x4444u);
      const uint32_t exp4 = (e_lo & ~m) | (e_hi & m);
      const uint32_t sm01 = __byte_perm(sm4, 0u, 0x4140u);
      const uint32_t ex01 = __byte_perm(exp4, 0u, 0x4140u);
      const uint32_t bf01 = ((sm01 & 0x00800080u) << 8) | (ex01 << 7) | (sm01 & 0x007F007Fu);
      const uint32_t sm23 = __byte_perm(sm4, 0u, 0x4342u);
      const uint32_t ex23 = __byte_perm(exp4, 0u, 0x4342u);
      const uint32_t bf23 = ((sm23 & 0x00800080u) << 8) | (ex23 << 7) | (sm23 & 0x007F007Fu);
      h01 = __floats2half2_rn(__uint_as_float(bf01 << 16), __uint_as_float(bf01 & 0xFFFF0000u));
      h23 = __floats2half2_rn(__uint_as_float(bf23 << 16), __uint_as_float(bf23 & 0xFFFF0000u));
    };
    half2 h0, h1, h2, h3;
    dec4(sm2_v.x, ex_v & 0xFFFFu, h0, h1);
    dec4(sm2_v.y, ex_v >> 16, h2, h3);
    return make_uint4(pack_h2_u32(h0), pack_h2_u32(h1), pack_h2_u32(h2), pack_h2_u32(h3));
  }

  __device__ __forceinline__ void store_smem(half (&sB)[2][128][32],
                                             int32_t /*k64_abs*/,
                                             int32_t /*tid*/,
                                             int32_t /*bk*/) const {
    if (active) {
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 0][off_even]) = decode8(sm0, ex0);
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 8][off_odd]) = decode8(sm1, ex1);
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 16][off_even]) = decode8(sm2, ex2);
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 24][off_odd]) = decode8(sm3, ex3);
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 0][off_even]) = z;
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 8][off_odd]) = z;
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 16][off_even]) = z;
      *reinterpret_cast<uint4*>(&sB[kh][row0_smem + 24][off_odd]) = z;
    }
  }

  static __device__ __forceinline__ float epilogue_scale(float global_scale) {
    return global_scale;
  }
};

// ============================================================================
// Unified SMEM-Staged Volta HMMA884 Kernel (v2: BN = 128, BK = 64, 2x2 warps)
//   - BM in {64, 80}: 256/320 threads, 24/26 KiB SMEM -> 2 CTAs/SM!
//   - 2x2 warp tiles (16x64 = 4 MmaAcc8 = 32 regs, 64 HMMA/K64), LDS.128!
//   - Zero bank conflicts, lmem == 0, stack == 0, regs <= 128
// ============================================================================
// Per-QuantTag CTA occupancy hint for BM=80 (320 threads):
//   - Tight QPN tags (NVFP4/FP8/INT8) fit in <=96 regs -> 2 CTAs/SM (20 warps/SM)
//   - Heavy W4A16/W8A16/RowMajor16 loaders use 104..116 regs -> min_blocks=1
//     (avoids any register spill while keeping 100% stack == 0B!).
template <typename QuantTag>
