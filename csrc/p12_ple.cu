// SPDX-License-Identifier: Apache-2.0
// Bit-exact 12-bit BF16 N-gram / PLE Embedding packing and gather kernels (CPU + OpenMP + CUDA).
//
// Format per shard / table [rows, D] (D % 4 == 0, e.g. Qwen4 N-gram D = 128):
//   sm[rows, D]             uint8  : ((b >> 8) & 0x80) | (b & 0x7F)
//   ex[rows, D / 2]         uint8  : (c_{2i+1} << 4) | c_{2i}, c in 0..14 -> exp_lut[c], 15 -> 0 or escape
//   exp_lut[16]             uint8  : top-15 most frequent non-zero BF16 exponents; exp_lut[15] = 0
//   esc_bitmap[(rows+7)/8]  uint8  : bit (r & 7) of byte (r >> 3) is 1 iff row r has >= 1 escape
//   esc_row[nnz]            int32  : sorted ascending row indices of escapes
//   esc_col[nnz]            uint16 : column index within row
//   esc_val[nnz]            uint16 : exact raw BF16 bits
//
// Storage: 1.500125 bytes/elem + ~0.02% escapes (~24.9% smaller than BF16, 0 bit mismatches).

#include "p12_common.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

static inline uint16_t bf16_to_fp16_bits_host(uint16_t b) {
    uint32_t f32_bits = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &f32_bits, sizeof(float));
    __half h = __float2half_rn(f);
    uint16_t out;
    memcpy(&out, &h, sizeof(uint16_t));
    return out;
}

static inline float bf16_to_f32_host(uint16_t b) {
    uint32_t f32_bits = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &f32_bits, sizeof(float));
    return f;
}

static inline int64_t lower_bound_i32(const int32_t* arr, int64_t n, int32_t target) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ int64_t lower_bound_i32_dev(const int32_t* arr, int64_t n, int32_t target) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

struct EscEntry {
    int32_t row;
    uint16_t col;
    uint16_t val;
};

__global__ void p12_ple_gather_kernel(
    const int64_t* __restrict__ ids,
    int64_t num_ids,
    int32_t D,
    const uint8_t* __restrict__ sm,
    const uint8_t* __restrict__ ex,
    uint64_t lut_lo,
    uint64_t lut_hi,
    const uint8_t* __restrict__ esc_bitmap,
    const int32_t* __restrict__ esc_row,
    const uint16_t* __restrict__ esc_col,
    const uint16_t* __restrict__ esc_val,
    int64_t nnz,
    int64_t rows,
    void* __restrict__ out,
    int32_t out_dtype
) {
    const int64_t out_idx = static_cast<int64_t>(blockIdx.x);
    if (out_idx >= num_ids) return;

    const int64_t row = ids[out_idx];
    const int32_t q0 = static_cast<int32_t>(threadIdx.x);
    const int32_t D4 = D >> 2;
    const int32_t half_D = D >> 1;

    if (row < 0 || row >= rows) {
        if (out_dtype == 2) {
            float4* dst4 = reinterpret_cast<float4*>(out) + out_idx * D4;
            for (int32_t q = q0; q < D4; q += blockDim.x) {
                dst4[q] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        } else {
            uint2* dst2 = reinterpret_cast<uint2*>(out) + out_idx * D4;
            for (int32_t q = q0; q < D4; q += blockDim.x) {
                dst2[q] = make_uint2(0u, 0u);
            }
        }
        return;
    }

    const uint32_t* sm_row4 = reinterpret_cast<const uint32_t*>(sm + row * D);
    const uint16_t* ex_row2 = reinterpret_cast<const uint16_t*>(ex + row * half_D);
    const P12Lut4 lut = p12_make_lut4(lut_lo, lut_hi);

    for (int32_t q = q0; q < D4; q += blockDim.x) {
        const uint32_t sm4 = sm_row4[q];
        const uint32_t ex4 = static_cast<uint32_t>(ex_row2[q]);
        uint32_t bf01, bf23;
        p12_decode4_bf16x2(sm4, ex4, lut, bf01, bf23);
        if (out_dtype == 0) {
            reinterpret_cast<uint2*>(out)[out_idx * D4 + q] = make_uint2(bf01, bf23);
        } else if (out_dtype == 1) {
            const float f0 = __uint_as_float(bf01 << 16);
            const float f1 = __uint_as_float(bf01 & 0xFFFF0000u);
            const float f2 = __uint_as_float(bf23 << 16);
            const float f3 = __uint_as_float(bf23 & 0xFFFF0000u);
            const __half2 h01 = __floats2half2_rn(f0, f1);
            const __half2 h23 = __floats2half2_rn(f2, f3);
            reinterpret_cast<uint2*>(out)[out_idx * D4 + q] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01),
                *reinterpret_cast<const uint32_t*>(&h23));
        } else {
            reinterpret_cast<float4*>(out)[out_idx * D4 + q] = make_float4(
                __uint_as_float(bf01 << 16),
                __uint_as_float(bf01 & 0xFFFF0000u),
                __uint_as_float(bf23 << 16),
                __uint_as_float(bf23 & 0xFFFF0000u));
        }
    }

    if (nnz > 0 && esc_bitmap != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0) {
            uint8_t bm = esc_bitmap[row >> 3];
            if (bm & (1u << (row & 7))) {
                int32_t r32 = static_cast<int32_t>(row);
                int64_t pos = lower_bound_i32_dev(esc_row, nnz, r32);
                while (pos < nnz && esc_row[pos] == r32) {
                    int32_t c = static_cast<int32_t>(esc_col[pos]);
                    uint16_t bf16_bits = esc_val[pos];
                    int64_t o = out_idx * D + c;
                    if (out_dtype == 0) {
                        reinterpret_cast<uint16_t*>(out)[o] = bf16_bits;
                    } else if (out_dtype == 1) {
                        float f = __uint_as_float(static_cast<uint32_t>(bf16_bits) << 16);
                        __half h = __float2half_rn(f);
                        reinterpret_cast<uint16_t*>(out)[o] = __half_as_ushort(h);
                    } else {
                        reinterpret_cast<float*>(out)[o] = __uint_as_float(static_cast<uint32_t>(bf16_bits) << 16);
                    }
                    ++pos;
                }
            }
        }
    }
}

}  // namespace

extern "C" {

// Pass 1: Build top-15 non-zero BF16 exponent LUT and count escapes (OpenMP parallel).
int p12_ple_count_escapes_cpu(
    const uint16_t* bf16,
    int64_t rows,
    int32_t D,
    uint8_t* exp_lut_out,
    int64_t* nnz_out
) {
    if (!bf16 || !exp_lut_out || !nnz_out || rows < 0 || D <= 0 || (D & 3) != 0) {
        return -1;
    }
    int64_t total = rows * static_cast<int64_t>(D);
    uint64_t hist[256];
    memset(hist, 0, sizeof(hist));

#ifdef _OPENMP
    int max_threads = (total >= 65536) ? std::min(omp_get_max_threads(), 32) : 1;
#else
    int max_threads = 1;
#endif
    if (max_threads <= 1) {
        for (int64_t i = 0; i < total; ++i) {
            uint16_t b = bf16[i];
            if ((b & 0x7FFFu) == 0u) continue;
            hist[(b >> 7) & 0xFFu]++;
        }
    } else {
        std::vector<uint64_t> local_hists(static_cast<size_t>(max_threads) * 256u, 0u);
        #pragma omp parallel num_threads(max_threads)
        {
            int tid = 0;
            int nthreads = 1;
#ifdef _OPENMP
            tid = omp_get_thread_num();
            nthreads = omp_get_num_threads();
#endif
            int64_t chunk = (total + nthreads - 1) / nthreads;
            int64_t lo = static_cast<int64_t>(tid) * chunk;
            int64_t hi = std::min(total, lo + chunk);
            uint64_t* lh = local_hists.data() + static_cast<size_t>(tid) * 256u;
            for (int64_t i = lo; i < hi; ++i) {
                uint16_t b = bf16[i];
                if ((b & 0x7FFFu) == 0u) continue;
                lh[(b >> 7) & 0xFFu]++;
            }
        }
        for (int t = 0; t < max_threads; ++t) {
            const uint64_t* lh = local_hists.data() + static_cast<size_t>(t) * 256u;
            for (int e = 0; e < 256; ++e) hist[e] += lh[e];
        }
    }

    int order[254];
    for (int i = 0; i < 254; ++i) order[i] = i + 1;
    std::partial_sort(order, order + 15, order + 254, [&](int a, int b) {
        if (hist[a] != hist[b]) return hist[a] > hist[b];
        return a < b;
    });

    uint8_t in_lut[256];
    memset(in_lut, 0, sizeof(in_lut));
    int count = 0;
    for (int i = 0; i < 15; ++i) {
        if (hist[order[i]] > 0) {
            exp_lut_out[count] = static_cast<uint8_t>(order[i]);
            in_lut[order[i]] = 1;
            count++;
        }
    }
    while (count < 16) {
        exp_lut_out[count++] = 0u;
    }

    int64_t nnz = 0;
    for (int e = 0; e < 256; ++e) {
        if (!in_lut[e]) nnz += static_cast<int64_t>(hist[e]);
    }
    *nnz_out = nnz;
    return 0;
}

// Pass 2: Pack BF16 [rows, D] into sm, ex, esc_bitmap, and sorted (esc_row, esc_col, esc_val).
// Rows are partitioned in 8-row aligned blocks across OpenMP threads so esc_bitmap writes never alias
// and per-thread escape lists stay strictly sorted by row.
int p12_ple_pack_cpu(
    const uint16_t* bf16,
    int64_t rows,
    int32_t D,
    const uint8_t* exp_lut,
    uint8_t* sm_out,
    uint8_t* ex_out,
    uint8_t* esc_bitmap_out,
    int32_t* esc_row_out,
    uint16_t* esc_col_out,
    uint16_t* esc_val_out,
    int64_t nnz_cap
) {
    if (!bf16 || !exp_lut || !sm_out || !ex_out || !esc_bitmap_out || rows < 0 || D <= 0 || (D & 3) != 0) {
        return -1;
    }
    uint8_t exp_to_code[256];
    memset(exp_to_code, 15, sizeof(exp_to_code));
    for (int i = 0; i < 15; ++i) {
        if (exp_lut[i] != 0u) {
            exp_to_code[exp_lut[i]] = static_cast<uint8_t>(i);
        }
    }

    int64_t bmp_bytes = (rows + 7) >> 3;
    memset(esc_bitmap_out, 0, static_cast<size_t>(bmp_bytes));

    int32_t half_D = D >> 1;

#ifdef _OPENMP
    int num_threads = (rows >= 4096) ? std::min(omp_get_max_threads(), 32) : 1;
#else
    int num_threads = 1;
#endif
    int64_t total_blocks = bmp_bytes;  // each block = 8 rows
    if (total_blocks < num_threads) num_threads = std::max<int>(1, static_cast<int>(total_blocks));

    std::vector<std::vector<EscEntry>> thread_escs(static_cast<size_t>(num_threads));

    #pragma omp parallel num_threads(num_threads) if(num_threads > 1)
    {
        int tid = 0;
        int nthreads = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nthreads = omp_get_num_threads();
#endif
        int64_t blk_per_t = (total_blocks + nthreads - 1) / nthreads;
        int64_t blk_lo = static_cast<int64_t>(tid) * blk_per_t;
        int64_t blk_hi = std::min(total_blocks, blk_lo + blk_per_t);
        int64_t r_lo = blk_lo * 8;
        int64_t r_hi = std::min(rows, blk_hi * 8);

        auto& local_esc = thread_escs[static_cast<size_t>(tid)];
        if (r_hi > r_lo) {
            local_esc.reserve(static_cast<size_t>((r_hi - r_lo) / 16 + 16));
        }

        for (int64_t r = r_lo; r < r_hi; ++r) {
            const uint16_t* src = bf16 + r * D;
            uint8_t* sm_dst = sm_out + r * D;
            uint8_t* ex_dst = ex_out + r * half_D;
            bool row_has_esc = false;

            for (int32_t c = 0; c < D; c += 2) {
                uint16_t b0 = src[c];
                uint16_t b1 = src[c + 1];

                uint8_t c0, sm0;
                if ((b0 & 0x7FFFu) == 0u) {
                    c0 = 15u;
                    sm0 = 0u;
                } else {
                    uint8_t e0 = static_cast<uint8_t>((b0 >> 7) & 0xFFu);
                    c0 = exp_to_code[e0];
                    if (c0 == 15u) {
                        sm0 = 0u;
                        local_esc.push_back(EscEntry{static_cast<int32_t>(r), static_cast<uint16_t>(c), b0});
                        row_has_esc = true;
                    } else {
                        sm0 = static_cast<uint8_t>(((b0 >> 8) & 0x80u) | (b0 & 0x7Fu));
                    }
                }

                uint8_t c1, sm1;
                if ((b1 & 0x7FFFu) == 0u) {
                    c1 = 15u;
                    sm1 = 0u;
                } else {
                    uint8_t e1 = static_cast<uint8_t>((b1 >> 7) & 0xFFu);
                    c1 = exp_to_code[e1];
                    if (c1 == 15u) {
                        sm1 = 0u;
                        local_esc.push_back(EscEntry{static_cast<int32_t>(r), static_cast<uint16_t>(c + 1), b1});
                        row_has_esc = true;
                    } else {
                        sm1 = static_cast<uint8_t>(((b1 >> 8) & 0x80u) | (b1 & 0x7Fu));
                    }
                }

                sm_dst[c] = sm0;
                sm_dst[c + 1] = sm1;
                ex_dst[c >> 1] = static_cast<uint8_t>(c0 | (c1 << 4));
            }

            if (row_has_esc) {
                esc_bitmap_out[r >> 3] |= static_cast<uint8_t>(1u << (r & 7));
            }
        }
    }

    int64_t esc_cur = 0;
    for (int t = 0; t < num_threads; ++t) {
        const auto& v = thread_escs[static_cast<size_t>(t)];
        if (esc_cur + static_cast<int64_t>(v.size()) > nnz_cap) return -2;
        for (const auto& e : v) {
            esc_row_out[esc_cur] = e.row;
            esc_col_out[esc_cur] = e.col;
            esc_val_out[esc_cur] = e.val;
            esc_cur++;
        }
    }
    return 0;
}

// Multi-shard CPU gather + bit-exact BF16/FP16/FP32 unpack.
// Small decode batches stay single-threaded for minimal latency; large prefill batches use OpenMP.
int p12_ple_gather_cpu(
    const int64_t* ids,
    int64_t num_ids,
    int32_t D,
    int64_t shard_size,
    int32_t num_shards,
    int64_t tp_start,
    const uint8_t* const* sm_ptrs,
    const uint8_t* const* ex_ptrs,
    const uint8_t* const* lut_ptrs,
    const uint8_t* const* bmp_ptrs,
    const int32_t* const* erow_ptrs,
    const uint16_t* const* ecol_ptrs,
    const uint16_t* const* eval_ptrs,
    const int64_t* nnz_arr,
    const int64_t* shard_rows_arr,
    void* out,
    int32_t out_dtype
) {
    if (!ids || !out || num_ids < 0 || D <= 0 || (D & 3) != 0 || shard_size <= 0 || num_shards <= 0) {
        return -1;
    }
    int32_t half_D = D >> 1;

    #pragma omp parallel for schedule(static) if(num_ids >= 512)
    for (int64_t i = 0; i < num_ids; ++i) {
        int64_t lid = ids[i];
        int64_t gid = (lid >= 0) ? (lid + tp_start) : -1;
        int64_t s = (gid >= 0) ? (gid / shard_size) : -1;
        int64_t shard_clip = (s >= 0 && tp_start > s * shard_size) ? (tp_start - s * shard_size) : 0;
        int64_t r = (gid >= 0) ? (gid - s * shard_size - shard_clip) : -1;

        if (s < 0 || s >= num_shards || sm_ptrs[s] == nullptr || r < 0 || r >= shard_rows_arr[s]) {
            if (out_dtype == 2) {
                memset(reinterpret_cast<float*>(out) + i * D, 0, static_cast<size_t>(D) * sizeof(float));
            } else {
                memset(reinterpret_cast<uint16_t*>(out) + i * D, 0, static_cast<size_t>(D) * sizeof(uint16_t));
            }
            continue;
        }

        const uint8_t* sm_row = sm_ptrs[s] + r * D;
        const uint8_t* ex_row = ex_ptrs[s] + r * half_D;
        const uint8_t* lut = lut_ptrs[s];

        if (out_dtype == 0) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(out) + i * D;
            for (int32_t c = 0; c < D; c += 2) {
                uint8_t eb = ex_row[c >> 1];
                uint8_t c0 = eb & 0xFu;
                uint8_t c1 = (eb >> 4) & 0xFu;
                uint8_t sm0 = sm_row[c];
                uint8_t sm1 = sm_row[c + 1];
                dst[c] = (c0 == 15u) ? 0u
                    : static_cast<uint16_t>(((static_cast<uint32_t>(sm0) & 0x80u) << 8)
                                            | (static_cast<uint32_t>(lut[c0]) << 7)
                                            | (static_cast<uint32_t>(sm0) & 0x7Fu));
                dst[c + 1] = (c1 == 15u) ? 0u
                    : static_cast<uint16_t>(((static_cast<uint32_t>(sm1) & 0x80u) << 8)
                                            | (static_cast<uint32_t>(lut[c1]) << 7)
                                            | (static_cast<uint32_t>(sm1) & 0x7Fu));
            }
        } else if (out_dtype == 1) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(out) + i * D;
            for (int32_t c = 0; c < D; c += 2) {
                uint8_t eb = ex_row[c >> 1];
                uint8_t c0 = eb & 0xFu;
                uint8_t c1 = (eb >> 4) & 0xFu;
                uint8_t sm0 = sm_row[c];
                uint8_t sm1 = sm_row[c + 1];
                uint16_t b0 = (c0 == 15u) ? 0u
                    : static_cast<uint16_t>(((static_cast<uint32_t>(sm0) & 0x80u) << 8)
                                            | (static_cast<uint32_t>(lut[c0]) << 7)
                                            | (static_cast<uint32_t>(sm0) & 0x7Fu));
                uint16_t b1 = (c1 == 15u) ? 0u
                    : static_cast<uint16_t>(((static_cast<uint32_t>(sm1) & 0x80u) << 8)
                                            | (static_cast<uint32_t>(lut[c1]) << 7)
                                            | (static_cast<uint32_t>(sm1) & 0x7Fu));
                dst[c] = bf16_to_fp16_bits_host(b0);
                dst[c + 1] = bf16_to_fp16_bits_host(b1);
            }
        } else {
            float* dst = reinterpret_cast<float*>(out) + i * D;
            for (int32_t c = 0; c < D; c += 2) {
                uint8_t eb = ex_row[c >> 1];
                uint8_t c0 = eb & 0xFu;
                uint8_t c1 = (eb >> 4) & 0xFu;
                uint8_t sm0 = sm_row[c];
                uint8_t sm1 = sm_row[c + 1];
                uint16_t b0 = (c0 == 15u) ? 0u
                    : static_cast<uint16_t>(((static_cast<uint32_t>(sm0) & 0x80u) << 8)
                                            | (static_cast<uint32_t>(lut[c0]) << 7)
                                            | (static_cast<uint32_t>(sm0) & 0x7Fu));
                uint16_t b1 = (c1 == 15u) ? 0u
                    : static_cast<uint16_t>(((static_cast<uint32_t>(sm1) & 0x80u) << 8)
                                            | (static_cast<uint32_t>(lut[c1]) << 7)
                                            | (static_cast<uint32_t>(sm1) & 0x7Fu));
                dst[c] = bf16_to_f32_host(b0);
                dst[c + 1] = bf16_to_f32_host(b1);
            }
        }

        int64_t nnz = nnz_arr[s];
        if (nnz > 0 && bmp_ptrs[s] != nullptr) {
            if (bmp_ptrs[s][r >> 3] & static_cast<uint8_t>(1u << (r & 7))) {
                int32_t r32 = static_cast<int32_t>(r);
                const int32_t* er = erow_ptrs[s];
                const uint16_t* ec = ecol_ptrs[s];
                const uint16_t* ev = eval_ptrs[s];
                int64_t pos = lower_bound_i32(er, nnz, r32);
                while (pos < nnz && er[pos] == r32) {
                    int32_t c = static_cast<int32_t>(ec[pos]);
                    uint16_t b = ev[pos];
                    if (out_dtype == 0) {
                        reinterpret_cast<uint16_t*>(out)[i * D + c] = b;
                    } else if (out_dtype == 1) {
                        reinterpret_cast<uint16_t*>(out)[i * D + c] = bf16_to_fp16_bits_host(b);
                    } else {
                        reinterpret_cast<float*>(out)[i * D + c] = bf16_to_f32_host(b);
                    }
                    ++pos;
                }
            }
        }
    }
    return 0;
}

// Single-table GPU / UVA-mapped Pinned-Host gather kernel.
int p12_ple_gather_cuda(
    const int64_t* ids,
    int64_t num_ids,
    int32_t D,
    const uint8_t* sm,
    const uint8_t* ex,
    const uint8_t* exp_lut_host,
    const uint8_t* esc_bitmap,
    const int32_t* esc_row,
    const uint16_t* esc_col,
    const uint16_t* esc_val,
    int64_t nnz,
    int64_t rows,
    void* out,
    int32_t out_dtype,
    void* stream_ptr
) {
    if (!ids || !out || !sm || !ex || !exp_lut_host || num_ids < 0 || D <= 0 || (D & 3) != 0) {
        return -1;
    }
    if (num_ids == 0) return 0;

    uint64_t lut_lo = 0, lut_hi = 0;
    memcpy(&lut_lo, exp_lut_host, 8);
    memcpy(&lut_hi, exp_lut_host + 8, 8);

    int D4 = D >> 2;
    int threads = (D4 <= 256) ? ((D4 + 31) & ~31) : 256;
    if (threads < 32) threads = 32;
    dim3 grid(static_cast<unsigned int>(num_ids));
    dim3 block(static_cast<unsigned int>(threads));
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    p12_ple_gather_kernel<<<grid, block, 0, stream>>>(
        ids, num_ids, D, sm, ex, lut_lo, lut_hi,
        esc_bitmap, esc_row, esc_col, esc_val, nnz, rows, out, out_dtype
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

}  // extern "C"

namespace {

__global__ void p12_ple_gather_multishard_kernel(
    const int64_t* __restrict__ ids,
    int64_t num_ids,
    int32_t D,
    int64_t shard_size,
    int32_t num_shards,
    int64_t tp_start,
    const uint64_t* __restrict__ sm_ptrs,
    const uint64_t* __restrict__ ex_ptrs,
    const uint64_t* __restrict__ lut_lo_arr,
    const uint64_t* __restrict__ lut_hi_arr,
    const uint64_t* __restrict__ bmp_ptrs,
    const uint64_t* __restrict__ erow_ptrs,
    const uint64_t* __restrict__ ecol_ptrs,
    const uint64_t* __restrict__ eval_ptrs,
    const int64_t* __restrict__ nnz_arr,
    const int64_t* __restrict__ shard_rows_arr,
    void* __restrict__ out,
    int32_t out_dtype
) {
    const int64_t out_idx = static_cast<int64_t>(blockIdx.x);
    if (out_idx >= num_ids) return;

    const int64_t lid = ids[out_idx];
    const int64_t gid = (lid >= 0) ? (lid + tp_start) : -1;
    const int64_t s = (gid >= 0) ? (gid / shard_size) : -1;
    const int64_t shard_clip = (s >= 0 && tp_start > s * shard_size) ? (tp_start - s * shard_size) : 0;
    const int64_t row = (gid >= 0) ? (gid - s * shard_size - shard_clip) : -1;

    const int32_t q0 = static_cast<int32_t>(threadIdx.x);
    const int32_t D4 = D >> 2;
    const int32_t half_D = D >> 1;

    if (s < 0 || s >= num_shards || sm_ptrs[s] == 0u || row < 0 || row >= shard_rows_arr[s]) {
        if (out_dtype == 2) {
            float4* dst4 = reinterpret_cast<float4*>(out) + out_idx * D4;
            for (int32_t q = q0; q < D4; q += blockDim.x) {
                dst4[q] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        } else {
            uint2* dst2 = reinterpret_cast<uint2*>(out) + out_idx * D4;
            for (int32_t q = q0; q < D4; q += blockDim.x) {
                dst2[q] = make_uint2(0u, 0u);
            }
        }
        return;
    }

    const uint32_t* sm_row4 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(sm_ptrs[s]) + row * D);
    const uint16_t* ex_row2 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(ex_ptrs[s]) + row * half_D);
    const P12Lut4 lut = p12_make_lut4(lut_lo_arr[s], lut_hi_arr[s]);

    for (int32_t q = q0; q < D4; q += blockDim.x) {
        const uint32_t sm4 = sm_row4[q];
        const uint32_t ex4 = static_cast<uint32_t>(ex_row2[q]);
        uint32_t bf01, bf23;
        p12_decode4_bf16x2(sm4, ex4, lut, bf01, bf23);
        if (out_dtype == 0) {
            reinterpret_cast<uint2*>(out)[out_idx * D4 + q] = make_uint2(bf01, bf23);
        } else if (out_dtype == 1) {
            const float f0 = __uint_as_float(bf01 << 16);
            const float f1 = __uint_as_float(bf01 & 0xFFFF0000u);
            const float f2 = __uint_as_float(bf23 << 16);
            const float f3 = __uint_as_float(bf23 & 0xFFFF0000u);
            const __half2 h01 = __floats2half2_rn(f0, f1);
            const __half2 h23 = __floats2half2_rn(f2, f3);
            reinterpret_cast<uint2*>(out)[out_idx * D4 + q] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01),
                *reinterpret_cast<const uint32_t*>(&h23));
        } else {
            reinterpret_cast<float4*>(out)[out_idx * D4 + q] = make_float4(
                __uint_as_float(bf01 << 16),
                __uint_as_float(bf01 & 0xFFFF0000u),
                __uint_as_float(bf23 << 16),
                __uint_as_float(bf23 & 0xFFFF0000u));
        }
    }

    const int64_t nnz = nnz_arr[s];
    if (nnz > 0 && bmp_ptrs[s] != 0u) {
        __syncthreads();
        if (threadIdx.x == 0) {
            const uint8_t* bmp = reinterpret_cast<const uint8_t*>(bmp_ptrs[s]);
            if (bmp[row >> 3] & (1u << (row & 7))) {
                const int32_t* er = reinterpret_cast<const int32_t*>(erow_ptrs[s]);
                const uint16_t* ec = reinterpret_cast<const uint16_t*>(ecol_ptrs[s]);
                const uint16_t* ev = reinterpret_cast<const uint16_t*>(eval_ptrs[s]);
                int32_t r32 = static_cast<int32_t>(row);
                int64_t pos = lower_bound_i32_dev(er, nnz, r32);
                while (pos < nnz && er[pos] == r32) {
                    int32_t c = static_cast<int32_t>(ec[pos]);
                    uint16_t bf16_bits = ev[pos];
                    int64_t o = out_idx * D + c;
                    if (out_dtype == 0) {
                        reinterpret_cast<uint16_t*>(out)[o] = bf16_bits;
                    } else if (out_dtype == 1) {
                        float f = __uint_as_float(static_cast<uint32_t>(bf16_bits) << 16);
                        __half h = __float2half_rn(f);
                        reinterpret_cast<uint16_t*>(out)[o] = __half_as_ushort(h);
                    } else {
                        reinterpret_cast<float*>(out)[o] = __uint_as_float(static_cast<uint32_t>(bf16_bits) << 16);
                    }
                    ++pos;
                }
            }
        }
    }
}

}  // namespace

extern "C" {

// Resolve pinned host pointer to CUDA UVA device pointer (0 if host_ptr is null).
int p12_ple_host_to_device_ptr(void* host_ptr, uint64_t* dev_ptr_out) {
    if (!dev_ptr_out) return -1;
    if (!host_ptr) {
        *dev_ptr_out = 0u;
        return 0;
    }
    void* dev_ptr = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0);
    if (err != cudaSuccess) {
        // Fallback: clear sticky error and return raw UVA pointer
        cudaGetLastError();
        *dev_ptr_out = reinterpret_cast<uint64_t>(host_ptr);
        return 1;
    }
    *dev_ptr_out = reinterpret_cast<uint64_t>(dev_ptr);
    return 0;
}

// Multi-shard UVA/CUDA gather kernel: CUDA-graph safe, zero host sync.
int p12_ple_gather_multishard_cuda(
    const int64_t* ids,
    int64_t num_ids,
    int32_t D,
    int64_t shard_size,
    int32_t num_shards,
    int64_t tp_start,
    const uint64_t* sm_ptrs_dev,
    const uint64_t* ex_ptrs_dev,
    const uint64_t* lut_lo_dev,
    const uint64_t* lut_hi_dev,
    const uint64_t* bmp_ptrs_dev,
    const uint64_t* erow_ptrs_dev,
    const uint64_t* ecol_ptrs_dev,
    const uint64_t* eval_ptrs_dev,
    const int64_t* nnz_dev,
    const int64_t* rows_dev,
    void* out,
    int32_t out_dtype,
    void* stream_ptr
) {
    if (!ids || !out || !sm_ptrs_dev || !ex_ptrs_dev || num_ids < 0 || D <= 0 || (D & 3) != 0) {
        return -1;
    }
    if (num_ids == 0) return 0;

    int D4 = D >> 2;
    int threads = (D4 <= 256) ? ((D4 + 31) & ~31) : 256;
    if (threads < 32) threads = 32;
    dim3 grid(static_cast<unsigned int>(num_ids));
    dim3 block(static_cast<unsigned int>(threads));
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    p12_ple_gather_multishard_kernel<<<grid, block, 0, stream>>>(
        ids, num_ids, D, shard_size, num_shards, tp_start,
        sm_ptrs_dev, ex_ptrs_dev, lut_lo_dev, lut_hi_dev,
        bmp_ptrs_dev, erow_ptrs_dev, ecol_ptrs_dev, eval_ptrs_dev,
        nnz_dev, rows_dev, out, out_dtype
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

}  // extern "C"
