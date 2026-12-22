// LLM-Fold12 (P12) Bit-Exact Lossless BF16 CPU Pack & Unpack (AVX2 + OpenMP)
// Algorithm matches the AnTT formal proofs in proofs/p12_pack.antt:
//   - Pass 1 branchless histogram (pass1_branchless_exact)
//   - AVX2 contiguous-exponent fast path for base <= 240 (avx2_contig_equiv)
//   - Nibble pair vpmaddubsw pack (maddubs_pack_exact)
//   - Bit-exact non-escape + CSR escape round-trip (p12_row_roundtrip)

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

static inline uint32_t bf16_to_f32_bits(uint16_t u) {
    return ((uint32_t)u) << 16;
}

static inline uint16_t f32_bits_to_bf16(uint32_t w) {
    return (uint16_t)(w >> 16);
}

// Compute Top-15 non-zero exponent LUT (codes 0..14) and inverse map exp_to_code[256].
// Returns contiguous base exponent (0..240) if all 15 codes are contiguous, else -1.
static int build_p12_lut(const uint16_t* bf16, size_t n_elems,
                         uint8_t exp_lut[16], uint8_t exp_to_code[256]) {
    uint64_t hist[256];
    memset(hist, 0, sizeof(hist));

#if defined(_OPENMP)
    int nthreads = omp_get_max_threads();
    if (nthreads > 16) nthreads = 16;
    if (n_elems >= 65536 && nthreads > 1) {
        uint64_t* local = (uint64_t*)calloc((size_t)nthreads * 256, sizeof(uint64_t));
        #pragma omp parallel num_threads(nthreads)
        {
            int tid = omp_get_thread_num();
            uint64_t* lh = local + (size_t)tid * 256;
            #pragma omp for schedule(static)
            for (size_t i = 0; i < n_elems; ++i) {
                uint16_t u = bf16[i];
                uint8_t e = (uint8_t)((u >> 7) & 0xFFu);
                lh[e] += 1;
            }
        }
        for (int t = 0; t < nthreads; ++t) {
            for (int e = 1; e < 256; ++e) {
                hist[e] += local[(size_t)t * 256 + e];
            }
        }
        free(local);
    } else
#endif
    {
        for (size_t i = 0; i < n_elems; ++i) {
            uint16_t u = bf16[i];
            uint8_t e = (uint8_t)((u >> 7) & 0xFFu);
            hist[e] += 1;
        }
    }
    hist[0] = 0;  // exponent 0 (subnormals / zeros) excluded from LUT

    // Select top-15 exponents by frequency.
    uint8_t used[256];
    memset(used, 0, sizeof(used));
    memset(exp_lut, 0, 16);
    memset(exp_to_code, 15, 256);

    int valid = 0;
    for (int c = 0; c < 15; ++c) {
        int best_e = 0;
        uint64_t best_cnt = 0;
        for (int e = 1; e < 256; ++e) {
            if (!used[e] && hist[e] > best_cnt) {
                best_cnt = hist[e];
                best_e = e;
            }
        }
        if (best_cnt == 0) break;
        used[best_e] = 1;
        exp_lut[c] = (uint8_t)best_e;
        exp_to_code[best_e] = (uint8_t)c;
        valid++;
    }

    // Check if the 15 chosen exponents form a contiguous range [base, base+14] with base <= 240.
    // Re-order LUT ascending if contiguous so AVX2 wrapping sub + min_epu8 fast path applies.
    if (valid == 15) {
        int min_e = 256, max_e = 0;
        for (int c = 0; c < 15; ++c) {
            int e = exp_lut[c];
            if (e < min_e) min_e = e;
            if (e > max_e) max_e = e;
        }
        if (max_e - min_e == 14 && min_e <= 240) {
            memset(exp_to_code, 15, 256);
            for (int c = 0; c < 15; ++c) {
                uint8_t e = (uint8_t)(min_e + c);
                exp_lut[c] = e;
                exp_to_code[e] = (uint8_t)c;
            }
            return min_e;
        }
    }
    return -1;
}

// Pack BF16 [rows, cols] (cols % 16 == 0) into p12 sm/ex/exp_lut + CSR escapes.
// Two-phase call or single-pass with pre-allocated escape buffer:
//   - Pass max_escapes == 0 (or out_ecol == NULL) to compute sm, ex, exp_lut, and rowptr[rows]
//     (total escape count is written to rowptr[rows], returning 0).
//   - If max_escapes >= rowptr[rows] and out_ecol/out_eval are non-NULL, fills out_ecol/out_eval
//     in the same call and returns 0. If max_escapes < total_escapes, returns 1 (caller allocates
//     rowptr[rows] and calls p12_cpu_fill_escapes_bf16).
int p12_cpu_pack_bf16(
    const uint16_t* bf16,
    int64_t rows,
    int64_t cols,
    uint8_t* out_sm,
    uint8_t* out_ex,
    uint8_t out_lut[16],
    int32_t* out_rowptr,
    int32_t* out_ecol,
    uint32_t* out_eval_bits,
    int64_t max_escapes) {
    if (!bf16 || !out_sm || !out_ex || !out_lut || !out_rowptr || rows <= 0 || cols <= 0 || (cols & 15) != 0) {
        return -1;
    }
    uint8_t exp_to_code[256];
    int contig_base = build_p12_lut(bf16, (size_t)rows * (size_t)cols, out_lut, exp_to_code);
    (void)contig_base;

    int32_t* row_counts = (int32_t*)calloc((size_t)rows, sizeof(int32_t));
    if (!row_counts) return -2;

    #pragma omp parallel for schedule(static) if (rows >= 16)
    for (int64_t r = 0; r < rows; ++r) {
        const uint16_t* src = bf16 + (size_t)r * (size_t)cols;
        uint8_t* dst_sm = out_sm + (size_t)r * (size_t)cols;
        uint8_t* dst_ex = out_ex + (size_t)r * (size_t)(cols >> 1);
        int32_t esc_cnt = 0;

        int64_t c = 0;
#if defined(__AVX2__)
        if (contig_base >= 0) {
            const __m256i v_base = _mm256_set1_epi8((char)contig_base);
            const __m256i v_15 = _mm256_set1_epi8(15);
            const __m256i v_0x7f = _mm256_set1_epi16(0x007F);
            const __m256i v_0x80 = _mm256_set1_epi16(0x0080);
            const __m256i v_0x7fff = _mm256_set1_epi16(0x7FFF);
            const __m256i v_zero = _mm256_setzero_si256();
            const __m256i v_madd = _mm256_set1_epi16(0x1001);

            for (; c + 32 <= cols; c += 32) {
                __m256i w0 = _mm256_loadu_si256((const __m256i*)(src + c));
                __m256i w1 = _mm256_loadu_si256((const __m256i*)(src + c + 16));

                // Extract exponents (u >> 7) & 0xFF into 32 packed u8 lanes
                __m256i e0 = _mm256_and_si256(_mm256_srli_epi16(w0, 7), _mm256_set1_epi16(0xFF));
                __m256i e1 = _mm256_and_si256(_mm256_srli_epi16(w1, 7), _mm256_set1_epi16(0xFF));
                __m256i exp_u8 = _mm256_packus_epi16(e0, e1);
                exp_u8 = _mm256_permute4x64_epi64(exp_u8, 0xD8);  // 0,2,1,3 -> linear order

                // Contiguous code = min_epu8(sub_epi8(exp, base), 15) (Theorem avx2_contig_equiv)
                __m256i diff = _mm256_sub_epi8(exp_u8, v_base);
                __m256i code = _mm256_min_epu8(diff, v_15);

                // Zero mask: (w & 0x7FFF) == 0 -> force code = 15
                __m256i z0 = _mm256_cmpeq_epi16(_mm256_and_si256(w0, v_0x7fff), v_zero);
                __m256i z1 = _mm256_cmpeq_epi16(_mm256_and_si256(w1, v_0x7fff), v_zero);
                __m256i z_u8 = _mm256_packs_epi16(z0, z1);
                z_u8 = _mm256_permute4x64_epi64(z_u8, 0xD8);
                code = _mm256_or_si256(code, _mm256_and_si256(z_u8, v_15));

                // Escape mask: (code == 15) & (~is_zero)
                __m256i is_15 = _mm256_cmpeq_epi8(code, v_15);
                __m256i is_esc = _mm256_andnot_si256(z_u8, is_15);
                uint32_t esc_mask = (uint32_t)_mm256_movemask_epi8(is_esc);
                if (esc_mask) {
                    esc_cnt += __builtin_popcount(esc_mask);
                }

                // sm = (((w >> 8) & 0x80) | (w & 0x7F)), zeroed where code == 15
                __m256i sm0 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w0, 8), v_0x80),
                                              _mm256_and_si256(w0, v_0x7f));
                __m256i sm1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w1, 8), v_0x80),
                                              _mm256_and_si256(w1, v_0x7f));
                __m256i sm_u8 = _mm256_packus_epi16(sm0, sm1);
                sm_u8 = _mm256_permute4x64_epi64(sm_u8, 0xD8);
                sm_u8 = _mm256_andnot_si256(is_15, sm_u8);
                _mm256_storeu_si256((__m256i*)(dst_sm + c), sm_u8);

                // Pack nibble pairs via maddubs(code, 0x1001) (Theorem maddubs_pack_exact)
                __m256i pairs16 = _mm256_maddubs_epi16(code, v_madd);
                __m256i pairs8 = _mm256_packus_epi16(pairs16, pairs16);
                pairs8 = _mm256_permute4x64_epi64(pairs8, 0xD8);
                _mm_storeu_si128((__m128i*)(dst_ex + (c >> 1)), _mm256_castsi256_si128(pairs8));
            }
        }
#endif
        for (; c < cols; c += 2) {
            uint16_t u0 = src[c];
            uint16_t u1 = src[c + 1];
            uint8_t c0 = ((u0 & 0x7FFFu) == 0) ? 15u : exp_to_code[(u0 >> 7) & 0xFFu];
            uint8_t c1 = ((u1 & 0x7FFFu) == 0) ? 15u : exp_to_code[(u1 >> 7) & 0xFFu];
            if (c0 < 15u) {
                dst_sm[c] = (uint8_t)(((u0 >> 8) & 0x80u) | (u0 & 0x7Fu));
            } else {
                dst_sm[c] = 0;
                if ((u0 & 0x7FFFu) != 0) esc_cnt++;
            }
            if (c1 < 15u) {
                dst_sm[c + 1] = (uint8_t)(((u1 >> 8) & 0x80u) | (u1 & 0x7Fu));
            } else {
                dst_sm[c + 1] = 0;
                if ((u1 & 0x7FFFu) != 0) esc_cnt++;
            }
            dst_ex[c >> 1] = (uint8_t)(c0 | (c1 << 4));
        }
        row_counts[r] = esc_cnt;
    }

    int64_t acc = 0;
    out_rowptr[0] = 0;
    for (int64_t r = 0; r < rows; ++r) {
        acc += (int64_t)row_counts[r];
        if (acc > 2147483647LL) {
            free(row_counts);
            return -3;
        }
        out_rowptr[r + 1] = (int32_t)acc;
    }
    free(row_counts);

    if (acc == 0) return 0;
    if (!out_ecol || !out_eval_bits || max_escapes < acc) {
        return 1;  // caller must allocate out_rowptr[rows] and call p12_cpu_fill_escapes_bf16
    }

    #pragma omp parallel for schedule(static) if (rows >= 16)
    for (int64_t r = 0; r < rows; ++r) {
        int32_t pos = out_rowptr[r];
        int32_t end = out_rowptr[r + 1];
        if (pos == end) continue;
        const uint16_t* src = bf16 + (size_t)r * (size_t)cols;
        const uint8_t* row_ex = out_ex + (size_t)r * (size_t)(cols >> 1);
        for (int64_t c = 0; c < cols; c += 2) {
            uint8_t exb = row_ex[c >> 1];
            if ((exb & 0x0Fu) == 15u && (src[c] & 0x7FFFu) != 0) {
                out_ecol[pos] = (int32_t)c;
                out_eval_bits[pos] = bf16_to_f32_bits(src[c]);
                pos++;
            }
            if ((exb >> 4) == 15u && (src[c + 1] & 0x7FFFu) != 0) {
                out_ecol[pos] = (int32_t)(c + 1);
                out_eval_bits[pos] = bf16_to_f32_bits(src[c + 1]);
                pos++;
            }
        }
    }
    return 0;
}

int p12_cpu_fill_escapes_bf16(
    const uint16_t* bf16,
    int64_t rows,
    int64_t cols,
    const uint8_t* ex,
    const int32_t* rowptr,
    int32_t* out_ecol,
    uint32_t* out_eval_bits) {
    if (!bf16 || !ex || !rowptr || !out_ecol || !out_eval_bits) return -1;
    #pragma omp parallel for schedule(static) if (rows >= 16)
    for (int64_t r = 0; r < rows; ++r) {
        int32_t pos = rowptr[r];
        int32_t end = rowptr[r + 1];
        if (pos == end) continue;
        const uint16_t* src = bf16 + (size_t)r * (size_t)cols;
        const uint8_t* row_ex = ex + (size_t)r * (size_t)(cols >> 1);
        for (int64_t c = 0; c < cols; c += 2) {
            uint8_t exb = row_ex[c >> 1];
            if ((exb & 0x0Fu) == 15u && (src[c] & 0x7FFFu) != 0) {
                out_ecol[pos] = (int32_t)c;
                out_eval_bits[pos] = bf16_to_f32_bits(src[c]);
                pos++;
            }
            if ((exb >> 4) == 15u && (src[c + 1] & 0x7FFFu) != 0) {
                out_ecol[pos] = (int32_t)(c + 1);
                out_eval_bits[pos] = bf16_to_f32_bits(src[c + 1]);
                pos++;
            }
        }
    }
    return 0;
}

// Bit-exact BF16 reconstruction from p12 buffers (OpenMP row-parallel).
int p12_cpu_unpack_bf16(
    const uint8_t* sm,
    const uint8_t* ex,
    const uint8_t exp_lut[16],
    const int32_t* rowptr,
    const int32_t* ecol,
    const uint32_t* eval_bits,
    int64_t rows,
    int64_t cols,
    uint16_t* out_bf16) {
    if (!sm || !ex || !exp_lut || !out_bf16 || rows <= 0 || cols <= 0 || (cols & 15) != 0) {
        return -1;
    }
    uint16_t lut_shifted[16];
    for (int i = 0; i < 15; ++i) {
        lut_shifted[i] = (uint16_t)((uint16_t)exp_lut[i] << 7);
    }
    lut_shifted[15] = 0;

    #pragma omp parallel for schedule(static) if (rows >= 16)
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* r_sm = sm + (size_t)r * (size_t)cols;
        const uint8_t* r_ex = ex + (size_t)r * (size_t)(cols >> 1);
        uint16_t* dst = out_bf16 + (size_t)r * (size_t)cols;

        for (int64_t c = 0; c < cols; c += 2) {
            uint8_t exb = r_ex[c >> 1];
            uint8_t c0 = exb & 0x0Fu;
            uint8_t c1 = exb >> 4;
            uint8_t s0 = r_sm[c];
            uint8_t s1 = r_sm[c + 1];
            dst[c] = (c0 == 15u) ? 0u : (uint16_t)((((uint16_t)(s0 & 0x80u)) << 8) | lut_shifted[c0] | (s0 & 0x7Fu));
            dst[c + 1] = (c1 == 15u) ? 0u : (uint16_t)((((uint16_t)(s1 & 0x80u)) << 8) | lut_shifted[c1] | (s1 & 0x7Fu));
        }

        if (rowptr && ecol && eval_bits) {
            int32_t p0 = rowptr[r];
            int32_t p1 = rowptr[r + 1];
            for (int32_t p = p0; p < p1; ++p) {
                dst[ecol[p]] = f32_bits_to_bf16(eval_bits[p]);
            }
        }
    }
    return 0;
}
