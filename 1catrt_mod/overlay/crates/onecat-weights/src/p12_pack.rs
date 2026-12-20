// SPDX-License-Identifier: Apache-2.0
// Pure-Rust LLM-Fold12 (P12) lossless 12-bit BF16 packer for 1CatRT `.1cw` rank files.
//
// Format (bit-exact BF16 lossless):
//   - `{prefix}.p12_sm`     [rows, cols]     uint8  (sign bit 7 + 7-bit BF16 mantissa; 0 where code == 15)
//   - `{prefix}.p12_ex`     [rows, cols/2]   uint8  (2x 4-bit LUT codes per byte: low nibble = even col)
//   - `{prefix}.p12_lut`    [16]             uint8  (top-15 BF16 exponents; byte 15 == 0)
//   - `{prefix}.p12_rowptr` [rows + 1]       int32  (CSR escape offsets, emitted when escapes > 0)
//   - `{prefix}.p12_ecol`   [E]              int32  (CSR escape col indices)
//   - `{prefix}.p12_eval`   [E]              fp32   (CSR escape exact BF16 values as FP32)

use anyhow::{Result, bail};

use crate::onecw_writer::OnecwWriter;

pub struct P12Packed {
    pub sm: Vec<u8>,
    pub ex: Vec<u8>,
    pub exp_lut: [u8; 16],
    pub rowptr: Vec<i32>,
    pub ecol: Vec<i32>,
    pub eval: Vec<f32>,
}

/// Losslessly packs a row-major `[rows, cols]` raw little-endian BF16 weight matrix into P12.
pub fn pack_bf16_to_p12(bf16_bytes: &[u8], rows: usize, cols: usize) -> Result<P12Packed> {
    if cols % 16 != 0 {
        bail!("P12 requires cols % 16 == 0, got cols={cols}");
    }
    let total = rows * cols;
    if bf16_bytes.len() != total * 2 {
        bail!(
            "P12 input byte length mismatch: expected {}, got {}",
            total * 2,
            bf16_bytes.len()
        );
    }

    // Pass 1: histogram of non-zero BF16 exponents.
    let mut hist = [0u64; 256];
    for chunk in bf16_bytes.chunks_exact(2) {
        let u = u16::from_le_bytes([chunk[0], chunk[1]]);
        if (u & 0x7FFF) != 0 {
            let exp = ((u >> 7) & 0xFF) as usize;
            hist[exp] += 1;
        }
    }

    // Pick top 15 most frequent exponents (excluding 0 if subnormal/zero).
    let mut exps: Vec<(u64, u8)> = (1u16..255u16)
        .filter_map(|e| {
            let c = hist[e as usize];
            if c > 0 { Some((c, e as u8)) } else { None }
        })
        .collect();
    exps.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut exp_lut = [0u8; 16];
    let mut exp_to_code = [15u8; 256];
    for (idx, &(_, e)) in exps.iter().take(15).enumerate() {
        exp_lut[idx] = e;
        exp_to_code[e as usize] = idx as u8;
    }
    exp_lut[15] = 0;

    // Pass 2: encode sm, ex, and CSR escapes.
    let mut sm = vec![0u8; total];
    let mut ex = vec![0u8; total / 2];
    let mut rowptr = Vec::with_capacity(rows + 1);
    let mut ecol: Vec<i32> = Vec::new();
    let mut eval: Vec<f32> = Vec::new();
    rowptr.push(0i32);

    for r in 0..rows {
        let row_off = r * cols;
        let row_bytes = &bf16_bytes[row_off * 2..(row_off + cols) * 2];
        let sm_row = &mut sm[row_off..row_off + cols];
        let ex_row = &mut ex[r * (cols / 2)..(r + 1) * (cols / 2)];

        for pair in 0..(cols / 2) {
            let c0 = pair * 2;
            let u0 = u16::from_le_bytes([row_bytes[c0 * 2], row_bytes[c0 * 2 + 1]]);
            let code0 = if (u0 & 0x7FFF) == 0 {
                sm_row[c0] = 0;
                15u8
            } else {
                let code = exp_to_code[((u0 >> 7) & 0xFF) as usize];
                if code < 15 {
                    sm_row[c0] = (((u0 >> 8) & 0x80) | (u0 & 0x7F)) as u8;
                    code
                } else {
                    sm_row[c0] = 0;
                    ecol.push(c0 as i32);
                    eval.push(f32::from_bits((u0 as u32) << 16));
                    15u8
                }
            };

            let c1 = c0 + 1;
            let u1 = u16::from_le_bytes([row_bytes[c1 * 2], row_bytes[c1 * 2 + 1]]);
            let code1 = if (u1 & 0x7FFF) == 0 {
                sm_row[c1] = 0;
                15u8
            } else {
                let code = exp_to_code[((u1 >> 7) & 0xFF) as usize];
                if code < 15 {
                    sm_row[c1] = (((u1 >> 8) & 0x80) | (u1 & 0x7F)) as u8;
                    code
                } else {
                    sm_row[c1] = 0;
                    ecol.push(c1 as i32);
                    eval.push(f32::from_bits((u1 as u32) << 16));
                    15u8
                }
            };

            ex_row[pair] = (code1 << 4) | code0;
        }
        rowptr.push(ecol.len() as i32);
    }

    Ok(P12Packed {
        sm,
        ex,
        exp_lut,
        rowptr,
        ecol,
        eval,
    })
}

/// Emits a raw BF16 `[rows, cols]` matrix into `OnecwWriter` as P12 tensors.
pub fn emit_p12_bf16_tensor(
    writer: &mut OnecwWriter,
    dst_prefix: &str,
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<()> {
    let p = pack_bf16_to_p12(bf16_bytes, rows, cols)?;
    writer.add_tensor(
        format!("{dst_prefix}.p12_sm"),
        Some(&p.sm),
        "uint8",
        "row_major",
        vec![rows as i64, cols as i64],
        p.sm.len() as u64,
        false,
        1.0,
        false,
    )?;
    writer.add_tensor(
        format!("{dst_prefix}.p12_ex"),
        Some(&p.ex),
        "uint8",
        "row_major",
        vec![rows as i64, (cols / 2) as i64],
        p.ex.len() as u64,
        false,
        1.0,
        false,
    )?;
    writer.add_tensor(
        format!("{dst_prefix}.p12_lut"),
        Some(&p.exp_lut),
        "uint8",
        "row_major",
        vec![16],
        16,
        false,
        1.0,
        false,
    )?;
    if !p.ecol.is_empty() {
        let rp_bytes: Vec<u8> = p.rowptr.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ec_bytes: Vec<u8> = p.ecol.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ev_bytes: Vec<u8> = p.eval.iter().flat_map(|v| v.to_le_bytes()).collect();
        writer.add_tensor(
            format!("{dst_prefix}.p12_rowptr"),
            Some(&rp_bytes),
            "int32",
            "row_major",
            vec![p.rowptr.len() as i64],
            rp_bytes.len() as u64,
            false,
            1.0,
            false,
        )?;
        writer.add_tensor(
            format!("{dst_prefix}.p12_ecol"),
            Some(&ec_bytes),
            "int32",
            "row_major",
            vec![p.ecol.len() as i64],
            ec_bytes.len() as u64,
            false,
            1.0,
            false,
        )?;
        writer.add_tensor(
            format!("{dst_prefix}.p12_eval"),
            Some(&ev_bytes),
            "fp32",
            "row_major",
            vec![p.eval.len() as i64],
            ev_bytes.len() as u64,
            false,
            1.0,
            false,
        )?;
    }
    Ok(())
}


/// P12 lossless compressed MoE experts `[E, rows_per_expert, cols]` matching `libp12_moe.so`.
pub struct P12MoePacked {
    pub num_experts: usize,
    pub rows_per_expert: usize,
    pub cols: usize,
    pub sm: Vec<u8>,       // [E * rows_per_expert, cols]
    pub ex: Vec<u8>,       // [E * rows_per_expert, cols / 2]
    pub luts: Vec<u8>,     // [E, 16]
    pub rowptr: Vec<i32>,  // [E * rows_per_expert + 1]
    pub ecol: Vec<i32>,    // [total_escapes]
    pub eval: Vec<f32>,    // [total_escapes]
}

/// Packs a contiguous BF16 `[E, rows_per_expert, cols]` tensor into per-expert-LUT P12 format.
pub fn pack_bf16_moe_to_p12(
    bf16_bytes: &[u8],
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
) -> Result<P12MoePacked> {
    let exp_elems = rows_per_expert * cols;
    let exp_bytes = exp_elems * 2;
    let expected = num_experts * exp_bytes;
    if bf16_bytes.len() != expected {
        bail!(
            "pack_bf16_moe_to_p12: expected {} bytes for [{}, {}, {}], got {}",
            expected,
            num_experts,
            rows_per_expert,
            cols,
            bf16_bytes.len()
        );
    }
    let total_rows = num_experts * rows_per_expert;
    let mut sm = Vec::with_capacity(total_rows * cols);
    let mut ex = Vec::with_capacity(total_rows * (cols / 2));
    let mut luts = Vec::with_capacity(num_experts * 16);
    let mut rowptr = Vec::with_capacity(total_rows + 1);
    let mut ecol: Vec<i32> = Vec::new();
    let mut eval: Vec<f32> = Vec::new();
    rowptr.push(0i32);

    for e in 0..num_experts {
        let slice = &bf16_bytes[e * exp_bytes..(e + 1) * exp_bytes];
        let p = pack_bf16_to_p12(slice, rows_per_expert, cols)?;
        sm.extend_from_slice(&p.sm);
        ex.extend_from_slice(&p.ex);
        luts.extend_from_slice(&p.exp_lut);
        let base_esc = ecol.len() as i32;
        for &rp in p.rowptr.iter().skip(1) {
            rowptr.push(base_esc + rp);
        }
        ecol.extend_from_slice(&p.ecol);
        eval.extend_from_slice(&p.eval);
    }

    Ok(P12MoePacked {
        num_experts,
        rows_per_expert,
        cols,
        sm,
        ex,
        luts,
        rowptr,
        ecol,
        eval,
    })
}

pub fn emit_p12_moe_onecw(
    writer: &mut OnecwWriter,
    dst_prefix: &str,
    p: &P12MoePacked,
) -> Result<()> {
    let total_rows = (p.num_experts * p.rows_per_expert) as i64;
    writer.add_tensor(
        format!("{dst_prefix}.p12_sm"),
        Some(&p.sm),
        "uint8",
        "row_major",
        vec![total_rows, p.cols as i64],
        p.sm.len() as u64,
        false,
        1.0,
        false,
    )?;
    writer.add_tensor(
        format!("{dst_prefix}.p12_ex"),
        Some(&p.ex),
        "uint8",
        "row_major",
        vec![total_rows, (p.cols / 2) as i64],
        p.ex.len() as u64,
        false,
        1.0,
        false,
    )?;
    writer.add_tensor(
        format!("{dst_prefix}.p12_lut"),
        Some(&p.luts),
        "uint8",
        "row_major",
        vec![p.num_experts as i64, 16],
        p.luts.len() as u64,
        false,
        1.0,
        false,
    )?;
    if !p.ecol.is_empty() {
        let rp_bytes: Vec<u8> = p.rowptr.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ec_bytes: Vec<u8> = p.ecol.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ev_bytes: Vec<u8> = p.eval.iter().flat_map(|v| v.to_le_bytes()).collect();
        writer.add_tensor(
            format!("{dst_prefix}.p12_rowptr"),
            Some(&rp_bytes),
            "int32",
            "row_major",
            vec![p.rowptr.len() as i64],
            rp_bytes.len() as u64,
            false,
            1.0,
            false,
        )?;
        writer.add_tensor(
            format!("{dst_prefix}.p12_ecol"),
            Some(&ec_bytes),
            "int32",
            "row_major",
            vec![p.ecol.len() as i64],
            ec_bytes.len() as u64,
            false,
            1.0,
            false,
        )?;
        writer.add_tensor(
            format!("{dst_prefix}.p12_eval"),
            Some(&ev_bytes),
            "fp32",
            "row_major",
            vec![p.eval.len() as i64],
            ev_bytes.len() as u64,
            false,
            1.0,
            false,
        )?;
    }
    Ok(())
}

pub fn emit_p12_moe_streamed(
    writer: &mut crate::stream_writer::StreamingOnecwWriter,
    dst_prefix: &str,
    p: &P12MoePacked,
) -> Result<()> {
    let total_rows = (p.num_experts * p.rows_per_expert) as i64;
    writer.add_tensor(
        format!("{dst_prefix}.p12_sm"),
        Some(&p.sm),
        "uint8",
        "row_major",
        vec![total_rows, p.cols as i64],
        p.sm.len() as u64,
        false,
        1.0,
        false,
    )?;
    writer.add_tensor(
        format!("{dst_prefix}.p12_ex"),
        Some(&p.ex),
        "uint8",
        "row_major",
        vec![total_rows, (p.cols / 2) as i64],
        p.ex.len() as u64,
        false,
        1.0,
        false,
    )?;
    writer.add_tensor(
        format!("{dst_prefix}.p12_lut"),
        Some(&p.luts),
        "uint8",
        "row_major",
        vec![p.num_experts as i64, 16],
        p.luts.len() as u64,
        false,
        1.0,
        false,
    )?;
    if !p.ecol.is_empty() {
        let rp_bytes: Vec<u8> = p.rowptr.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ec_bytes: Vec<u8> = p.ecol.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ev_bytes: Vec<u8> = p.eval.iter().flat_map(|v| v.to_le_bytes()).collect();
        writer.add_tensor(
            format!("{dst_prefix}.p12_rowptr"),
            Some(&rp_bytes),
            "int32",
            "row_major",
            vec![p.rowptr.len() as i64],
            rp_bytes.len() as u64,
            false,
            1.0,
            false,
        )?;
        writer.add_tensor(
            format!("{dst_prefix}.p12_ecol"),
            Some(&ec_bytes),
            "int32",
            "row_major",
            vec![p.ecol.len() as i64],
            ec_bytes.len() as u64,
            false,
            1.0,
            false,
        )?;
        writer.add_tensor(
            format!("{dst_prefix}.p12_eval"),
            Some(&ev_bytes),
            "fp32",
            "row_major",
            vec![p.eval.len() as i64],
            ev_bytes.len() as u64,
            false,
            1.0,
            false,
        )?;
    }
    Ok(())
}
