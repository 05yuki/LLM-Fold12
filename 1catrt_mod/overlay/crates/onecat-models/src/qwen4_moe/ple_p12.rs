//! LLM-Fold12 Qwen4 lossless P12 PLE row decoder (extracted overlay).

#[inline]
pub(super) fn decode_p12_ple_row(
    table: &[u8],
    row_idx: usize,
    row_dim: usize,
    fp16_lut: &[u16; 4096],
    esc_bytes: Option<&[u8]>,
    out_fp16: &mut [u16],
) {
    let stride = row_dim + row_dim / 2;
    let base = row_idx * stride;
    let sm = &table[base..base + row_dim];
    let ex = &table[base + row_dim..base + stride];
    let mut has_esc = false;
    for c2 in 0..(row_dim / 2) {
        let eb = ex[c2];
        let code0 = (eb & 0x0F) as usize;
        let code1 = (eb >> 4) as usize;
        let c0 = c2 * 2;
        let c1 = c0 + 1;
        if code0 == 15 || code1 == 15 {
            has_esc = true;
        }
        out_fp16[c0] = fp16_lut[(code0 << 8) | (sm[c0] as usize)];
        out_fp16[c1] = fp16_lut[(code1 << 8) | (sm[c1] as usize)];
    }
    if has_esc && let Some(esc) = esc_bytes {
        let n = esc.len() / 8;
        if n > 0 {
            let target = row_idx as u32;
            let mut lo = 0usize;
            let mut hi = n;
            while lo < hi {
                let mid = (lo + hi) / 2;
                let r = u32::from_le_bytes([
                    esc[mid * 8],
                    esc[mid * 8 + 1],
                    esc[mid * 8 + 2],
                    esc[mid * 8 + 3],
                ]);
                if r < target {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            while lo < n {
                let o = lo * 8;
                let r = u32::from_le_bytes([esc[o], esc[o + 1], esc[o + 2], esc[o + 3]]);
                if r != target {
                    break;
                }
                let col = u16::from_le_bytes([esc[o + 4], esc[o + 5]]) as usize;
                let bf = u16::from_le_bytes([esc[o + 6], esc[o + 7]]);
                if col < row_dim {
                    out_fp16[col] = onecat_weights::f32_to_f16(f32::from_bits((bf as u32) << 16));
                }
                lo += 1;
            }
        }
    }
}
