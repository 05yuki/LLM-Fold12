"""LLM-Fold12 (p12) cross-vendor Vulkan compute backend (via wgpu Vulkan/Metal).

Implements FORMAT.md Section 2 bit-exact 12-bit BF16 weight format:
  - sm:      uint8[rows, cols]       ((b >> 8) & 0x80) | (b & 0x7F)
  - ex:      uint8[rows, cols // 2]  two 4-bit exponent codes per byte (0..14 -> LUT, 15 -> 0/escape)
  - exp_lut: uint8[16]               top-15 non-zero BF16 exponents, entry 15 = 0
  - CSR escapes: rowptr[rows + 1] (i32), ecol[nnz] (i32), ev[nnz] (f32)

Target backends:
  - Mesa Lavapipe (CPU Vulkan software emulator, VK_ICD_FILENAMES=.../lvp_icd.json)
  - AMD RADV Vulkan, Intel ANV Vulkan, NVIDIA Vulkan
  - Apple Silicon Metal (via wgpu)
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import wgpu


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def f32_to_bf16_u16(f32: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> BF16 uint16."""
    u32 = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype(np.uint16)


@dataclass
class P12Packed:
    rows: int
    cols: int
    sm: np.ndarray        # uint8[rows, cols]
    ex: np.ndarray        # uint8[rows, cols // 2]
    exp_lut: np.ndarray   # uint8[16]
    rowptr: np.ndarray    # int32[rows + 1]
    ecol: np.ndarray      # int32[max(1, nnz)]
    ev: np.ndarray        # float32[max(1, nnz)]
    nnz: int

    @property
    def nbytes_p12(self) -> int:
        return int(self.sm.nbytes + self.ex.nbytes + self.exp_lut.nbytes
                   + self.rowptr.nbytes + self.nnz * 8)

    @property
    def nbytes_bf16(self) -> int:
        return int(self.rows * self.cols * 2)


_MAX_WG_DIM = 65535


def _dispatch_2d(n_wg: int, max_x: int = _MAX_WG_DIM) -> tuple[int, int]:
    """Split a 1D workgroup count into (wg_x, wg_y) within WebGPU's 65535 per-axis limit."""
    if n_wg <= max_x:
        return max(1, int(n_wg)), 1
    wg_y = (int(n_wg) + max_x - 1) // max_x
    wg_x = (int(n_wg) + wg_y - 1) // wg_y
    return wg_x, wg_y


def pack_bf16_p12(bf16_u16: np.ndarray) -> P12Packed:
    """Pack a 2D BF16 uint16 weight matrix [rows, cols] (cols % 8 == 0) into FORMAT.md p12."""
    assert bf16_u16.ndim == 2 and bf16_u16.dtype == np.uint16
    rows, cols = bf16_u16.shape
    if not rows or not cols or cols % 8:
        raise ValueError("Expected a nonempty matrix with a multiple of 8 columns")

    # Normalize -0.0 (0x8000) to +0.0 (0x0000) per FORMAT.md
    w = bf16_u16.copy()
    w[w == np.uint16(0x8000)] = np.uint16(0x0000)

    exp = ((w >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
    # Count non-zero exponents (1..254)
    nz_mask = (w != 0) & (exp >= 1) & (exp <= 254)
    counts = np.bincount(exp[nz_mask], minlength=256)
    counts[0] = 0
    counts[255] = 0
    top15 = np.argsort(-counts)[:15].astype(np.uint8)
    exp_lut = np.zeros(16, dtype=np.uint8)
    exp_lut[:15] = top15
    exp_lut[15] = 0

    # Reverse LUT: exp -> code (0..14), default 15 (zero or escape)
    rev = np.full(256, 15, dtype=np.uint8)
    for idx in range(15):
        if counts[top15[idx]] > 0:
            rev[top15[idx]] = idx

    codes = rev[exp]
    codes[w == 0] = 15

    # Escapes: non-zero elements whose code == 15
    esc_mask = (w != 0) & (codes == 15)
    sm = (((w >> np.uint16(8)) & np.uint16(0x80)) | (w & np.uint16(0x7F))).astype(np.uint8)
    sm[esc_mask] = 0

    # Pack two 4-bit codes per byte: low nibble = even col, high nibble = odd col
    ex = (codes[:, 0::2] | (codes[:, 1::2] << np.uint8(4))).astype(np.uint8)

    # CSR escape table
    esc_r, esc_c = np.nonzero(esc_mask)
    nnz = int(len(esc_r))
    rowptr = np.zeros(rows + 1, dtype=np.int32)
    if nnz > 0:
        row_counts = np.bincount(esc_r, minlength=rows)
        np.cumsum(row_counts, out=rowptr[1:])
        ecol = esc_c.astype(np.int32)
        ev = bf16_u16_to_f32(w[esc_r, esc_c]).astype(np.float32)
    else:
        ecol = np.zeros(1, dtype=np.int32)
        ev = np.zeros(1, dtype=np.float32)

    return P12Packed(
        rows=rows, cols=cols,
        sm=np.ascontiguousarray(sm),
        ex=np.ascontiguousarray(ex),
        exp_lut=np.ascontiguousarray(exp_lut),
        rowptr=np.ascontiguousarray(rowptr),
        ecol=np.ascontiguousarray(ecol),
        ev=np.ascontiguousarray(ev),
        nnz=nnz,
    )


WGSL_UNPACK = """
struct Params {
    rows: u32,
    cols: u32,
    lut0: u32,
    lut1: u32,
    lut2: u32,
    lut3: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> sm_u32: array<u32>;
@group(0) @binding(2) var<storage, read> ex_u32: array<u32>;
@group(0) @binding(3) var<storage, read> rowptr: array<i32>;
@group(0) @binding(4) var<storage, read> ecol: array<i32>;
@group(0) @binding(5) var<storage, read> ev: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_u32: array<u32>;

fn lut_lookup(code: u32) -> u32 {
    let word_idx = code >> 2u;
    let shift = (code & 3u) * 8u;
    var w: u32 = params.lut0;
    if (word_idx == 1u) { w = params.lut1; }
    else if (word_idx == 2u) { w = params.lut2; }
    else if (word_idx == 3u) { w = params.lut3; }
    return (w >> shift) & 0xFFu;
}

fn decode_bf16_u16(sm: u32, code: u32) -> u32 {
    if (code == 15u) { return 0u; }
    let e = lut_lookup(code);
    return ((sm & 0x80u) << 8u) | (e << 7u) | (sm & 0x7Fu);
}

// Each thread unpacks 8 elements (2 sm_u32, 1 ex_u32 -> 4 out_u32 of packed bf16 pairs)
@compute @workgroup_size(64, 1, 1)
fn main_dense(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let grp_per_row = params.cols >> 3u;
    let total_grps = params.rows * grp_per_row;
    let idx = gid.x + gid.y * grid.x * 64u;
    if (idx >= total_grps) { return; }

    let ex_word = ex_u32[idx];
    let sm0 = sm_u32[idx * 2u];
    let sm1 = sm_u32[idx * 2u + 1u];

    let b0 = decode_bf16_u16((sm0 >> 0u) & 0xFFu,  (ex_word >> 0u) & 0xFu);
    let b1 = decode_bf16_u16((sm0 >> 8u) & 0xFFu,  (ex_word >> 4u) & 0xFu);
    let b2 = decode_bf16_u16((sm0 >> 16u) & 0xFFu, (ex_word >> 8u) & 0xFu);
    let b3 = decode_bf16_u16((sm0 >> 24u) & 0xFFu, (ex_word >> 12u) & 0xFu);
    let b4 = decode_bf16_u16((sm1 >> 0u) & 0xFFu,  (ex_word >> 16u) & 0xFu);
    let b5 = decode_bf16_u16((sm1 >> 8u) & 0xFFu,  (ex_word >> 20u) & 0xFu);
    let b6 = decode_bf16_u16((sm1 >> 16u) & 0xFFu, (ex_word >> 24u) & 0xFu);
    let b7 = decode_bf16_u16((sm1 >> 24u) & 0xFFu, (ex_word >> 28u) & 0xFu);

    let out_base = idx * 4u;
    out_u32[out_base + 0u] = b0 | (b1 << 16u);
    out_u32[out_base + 1u] = b2 | (b3 << 16u);
    out_u32[out_base + 2u] = b4 | (b5 << 16u);
    out_u32[out_base + 3u] = b6 | (b7 << 16u);
}

// Patch CSR escapes row-by-row (one thread per row; zero write-write races)
@compute @workgroup_size(64, 1, 1)
fn main_escapes(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let r = gid.x + gid.y * grid.x * 64u;
    if (r >= params.rows) { return; }
    let start = rowptr[r];
    let end = rowptr[r + 1u];
    let row_u32_base = (r * params.cols) >> 1u;
    for (var k: i32 = start; k < end; k = k + 1) {
        let c = u32(ecol[k]);
        let fbits = bitcast<u32>(ev[k]);
        let bf16 = fbits >> 16u;
        let word_idx = row_u32_base + (c >> 1u);
        let cur = out_u32[word_idx];
        if ((c & 1u) == 0u) {
            out_u32[word_idx] = (cur & 0xFFFF0000u) | bf16;
        } else {
            out_u32[word_idx] = (cur & 0x0000FFFFu) | (bf16 << 16u);
        }
    }
}
"""


WGSL_P12_GEMV_SUBGROUP = """
struct Params { rows: u32, cols: u32, lut0: u32, lut1: u32, lut2: u32, lut3: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> sm_v4: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> ex_v2: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> rowptr: array<i32>;
@group(0) @binding(4) var<storage, read> ecol: array<i32>;
@group(0) @binding(5) var<storage, read> ev: array<f32>;
@group(0) @binding(6) var<storage, read> x_v4: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> y_vec: array<f32>;

fn dec1(sm: u32, c: u32, l0: u32, l1: u32, l2: u32, l3: u32) -> f32 {
    let w = select(select(l0, l1, (c & 4u) != 0u), select(l2, l3, (c & 4u) != 0u), (c & 8u) != 0u);
    let e = (w >> ((c & 3u) << 3u)) & 0xFFu;
    return bitcast<f32>(((sm & 0x80u) << 24u) | (e << 23u) | ((sm & 0x7Fu) << 16u));
}

fn decode4(smw: u32, ex16: u32, l0: u32, l1: u32, l2: u32, l3: u32) -> vec4<f32> {
    return vec4<f32>(
        dec1(smw & 0xFFu,          ex16 & 0xFu,         l0, l1, l2, l3),
        dec1((smw >> 8u) & 0xFFu,  (ex16 >> 4u) & 0xFu, l0, l1, l2, l3),
        dec1((smw >> 16u) & 0xFFu, (ex16 >> 8u) & 0xFu, l0, l1, l2, l3),
        dec1(smw >> 24u,           ex16 >> 12u,         l0, l1, l2, l3),
    );
}

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let wg = wid.y * grid.x + wid.x;
    let r = wg * 4u + lid.y;
    if (r >= params.rows) { return; }
    let lane = lid.x;
    let l0 = params.lut0; let l1 = params.lut1; let l2 = params.lut2; let l3 = params.lut3;
    let v16_per_row = params.cols >> 4u;
    let row_base = r * v16_per_row;
    var acc: vec4<f32> = vec4<f32>(0.0);
    for (var g: u32 = lane; g < v16_per_row; g = g + 32u) {
        let sm = sm_v4[row_base + g];
        let ex = ex_v2[row_base + g];
        let xb = g << 2u;
        acc = fma(decode4(sm.x, ex.x & 0xFFFFu, l0, l1, l2, l3), x_v4[xb + 0u], acc);
        acc = fma(decode4(sm.y, ex.x >> 16u,    l0, l1, l2, l3), x_v4[xb + 1u], acc);
        acc = fma(decode4(sm.z, ex.y & 0xFFFFu, l0, l1, l2, l3), x_v4[xb + 2u], acc);
        acc = fma(decode4(sm.w, ex.y >> 16u,    l0, l1, l2, l3), x_v4[xb + 3u], acc);
    }
    var sum: f32 = (acc.x + acc.y) + (acc.z + acc.w);
    let start = rowptr[r];
    let end = rowptr[r + 1u];
    for (var k: i32 = start + i32(lane); k < end; k = k + 32) {
        let c = u32(ecol[k]);
        sum = fma(ev[k], x_v4[c >> 2u][c & 3u], sum);
    }
    sum = subgroupAdd(sum);
    if (lane == 0u) { y_vec[r] = sum; }
}
"""


WGSL_P12_GEMV_PORTABLE = """
struct Params { rows: u32, cols: u32, lut0: u32, lut1: u32, lut2: u32, lut3: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> sm_v4: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> ex_v2: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> rowptr: array<i32>;
@group(0) @binding(4) var<storage, read> ecol: array<i32>;
@group(0) @binding(5) var<storage, read> ev: array<f32>;
@group(0) @binding(6) var<storage, read> x_v4: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> y_vec: array<f32>;

const WG: u32 = 64u;
var<workgroup> sh_sum: array<f32, 64>;

fn dec1(sm: u32, c: u32, l0: u32, l1: u32, l2: u32, l3: u32) -> f32 {
    let w = select(select(l0, l1, (c & 4u) != 0u), select(l2, l3, (c & 4u) != 0u), (c & 8u) != 0u);
    let e = (w >> ((c & 3u) << 3u)) & 0xFFu;
    return bitcast<f32>(((sm & 0x80u) << 24u) | (e << 23u) | ((sm & 0x7Fu) << 16u));
}

fn decode4(smw: u32, ex16: u32, l0: u32, l1: u32, l2: u32, l3: u32) -> vec4<f32> {
    return vec4<f32>(
        dec1(smw & 0xFFu,          ex16 & 0xFu,         l0, l1, l2, l3),
        dec1((smw >> 8u) & 0xFFu,  (ex16 >> 4u) & 0xFu, l0, l1, l2, l3),
        dec1((smw >> 16u) & 0xFFu, (ex16 >> 8u) & 0xFu, l0, l1, l2, l3),
        dec1(smw >> 24u,           ex16 >> 12u,         l0, l1, l2, l3),
    );
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let r = wid.y * grid.x + wid.x;
    if (r >= params.rows) { return; }
    let tid = lid.x;
    let l0 = params.lut0; let l1 = params.lut1; let l2 = params.lut2; let l3 = params.lut3;
    let v16_per_row = params.cols >> 4u;
    let row_base = r * v16_per_row;
    var acc: vec4<f32> = vec4<f32>(0.0);
    for (var g: u32 = tid; g < v16_per_row; g = g + WG) {
        let sm = sm_v4[row_base + g];
        let ex = ex_v2[row_base + g];
        let xb = g << 2u;
        acc = fma(decode4(sm.x, ex.x & 0xFFFFu, l0, l1, l2, l3), x_v4[xb + 0u], acc);
        acc = fma(decode4(sm.y, ex.x >> 16u,    l0, l1, l2, l3), x_v4[xb + 1u], acc);
        acc = fma(decode4(sm.z, ex.y & 0xFFFFu, l0, l1, l2, l3), x_v4[xb + 2u], acc);
        acc = fma(decode4(sm.w, ex.y >> 16u,    l0, l1, l2, l3), x_v4[xb + 3u], acc);
    }
    var sum: f32 = (acc.x + acc.y) + (acc.z + acc.w);
    if (tid == 0u) {
        let start = rowptr[r];
        let end = rowptr[r + 1u];
        for (var k: i32 = start; k < end; k = k + 1) {
            let c = u32(ecol[k]);
            sum = fma(ev[k], x_v4[c >> 2u][c & 3u], sum);
        }
    }
    sh_sum[tid] = sum;
    workgroupBarrier();
    var stride: u32 = WG >> 1u;
    while (stride > 0u) {
        if (tid < stride) { sh_sum[tid] = sh_sum[tid] + sh_sum[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) { y_vec[r] = sh_sum[0]; }
}
"""


WGSL_BF16_GEMV_SUBGROUP = """
struct Params { rows: u32, cols: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_v4: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x_v4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y_vec: array<f32>;

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let wg = wid.y * grid.x + wid.x;
    let r = wg * 4u + lid.y;
    if (r >= params.rows) { return; }
    let lane = lid.x;
    let v8_per_row = params.cols >> 3u;
    let row_base = r * v8_per_row;
    var acc: vec4<f32> = vec4<f32>(0.0);
    for (var g: u32 = lane; g < v8_per_row; g = g + 32u) {
        let w = w_v4[row_base + g];
        let xb = g << 1u;
        let w0 = vec4<f32>(
            bitcast<f32>((w.x & 0xFFFFu) << 16u), bitcast<f32>(w.x & 0xFFFF0000u),
            bitcast<f32>((w.y & 0xFFFFu) << 16u), bitcast<f32>(w.y & 0xFFFF0000u),
        );
        let w1 = vec4<f32>(
            bitcast<f32>((w.z & 0xFFFFu) << 16u), bitcast<f32>(w.z & 0xFFFF0000u),
            bitcast<f32>((w.w & 0xFFFFu) << 16u), bitcast<f32>(w.w & 0xFFFF0000u),
        );
        acc = fma(w0, x_v4[xb], acc);
        acc = fma(w1, x_v4[xb + 1u], acc);
    }
    let sum = subgroupAdd((acc.x + acc.y) + (acc.z + acc.w));
    if (lane == 0u) { y_vec[r] = sum; }
}
"""


WGSL_BF16_GEMV_PORTABLE = """
struct Params { rows: u32, cols: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_v4: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x_v4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y_vec: array<f32>;

const WG: u32 = 64u;
var<workgroup> sh_sum: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let r = wid.y * grid.x + wid.x;
    if (r >= params.rows) { return; }
    let tid = lid.x;
    let v8_per_row = params.cols >> 3u;
    let row_base = r * v8_per_row;
    var acc: vec4<f32> = vec4<f32>(0.0);
    for (var g: u32 = tid; g < v8_per_row; g = g + WG) {
        let w = w_v4[row_base + g];
        let xb = g << 1u;
        let w0 = vec4<f32>(
            bitcast<f32>((w.x & 0xFFFFu) << 16u), bitcast<f32>(w.x & 0xFFFF0000u),
            bitcast<f32>((w.y & 0xFFFFu) << 16u), bitcast<f32>(w.y & 0xFFFF0000u),
        );
        let w1 = vec4<f32>(
            bitcast<f32>((w.z & 0xFFFFu) << 16u), bitcast<f32>(w.z & 0xFFFF0000u),
            bitcast<f32>((w.w & 0xFFFFu) << 16u), bitcast<f32>(w.w & 0xFFFF0000u),
        );
        acc = fma(w0, x_v4[xb], acc);
        acc = fma(w1, x_v4[xb + 1u], acc);
    }
    sh_sum[tid] = (acc.x + acc.y) + (acc.z + acc.w);
    workgroupBarrier();
    var stride: u32 = WG >> 1u;
    while (stride > 0u) {
        if (tid < stride) { sh_sum[tid] = sh_sum[tid] + sh_sum[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) { y_vec[r] = sh_sum[0]; }
}
"""



WGSL_P12_GEMM_SUBGROUP = """
struct Params { rows: u32, cols: u32, lut0: u32, lut1: u32, lut2: u32, lut3: u32, m_dim: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> sm_v4: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> ex_v2: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> rowptr: array<i32>;
@group(0) @binding(4) var<storage, read> ecol: array<i32>;
@group(0) @binding(5) var<storage, read> ev: array<f32>;
@group(0) @binding(6) var<storage, read> x_v4: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> y_mat: array<f32>;

fn dec1(sm: u32, c: u32, l0: u32, l1: u32, l2: u32, l3: u32) -> f32 {
    let w = select(select(l0, l1, (c & 4u) != 0u), select(l2, l3, (c & 4u) != 0u), (c & 8u) != 0u);
    let e = (w >> ((c & 3u) << 3u)) & 0xFFu;
    return bitcast<f32>(((sm & 0x80u) << 24u) | (e << 23u) | ((sm & 0x7Fu) << 16u));
}

fn decode4(smw: u32, ex16: u32, l0: u32, l1: u32, l2: u32, l3: u32) -> vec4<f32> {
    return vec4<f32>(
        dec1(smw & 0xFFu,          ex16 & 0xFu,         l0, l1, l2, l3),
        dec1((smw >> 8u) & 0xFFu,  (ex16 >> 4u) & 0xFu, l0, l1, l2, l3),
        dec1((smw >> 16u) & 0xFFu, (ex16 >> 8u) & 0xFu, l0, l1, l2, l3),
        dec1(smw >> 24u,           ex16 >> 12u,         l0, l1, l2, l3),
    );
}

// Each warp computes 1 output row n across TM=4 batch tokens (m0..m0+3), reusing decoded weights 4x
@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let wg = wid.z * grid.x + wid.x;
    let n = wg * 4u + lid.y;
    let m0 = wid.y * 4u;
    if (n >= params.rows || m0 >= params.m_dim) { return; }
    let lane = lid.x;
    let M = params.m_dim;
    let l0 = params.lut0; let l1 = params.lut1; let l2 = params.lut2; let l3 = params.lut3;

    let v16_per_row = params.cols >> 4u;
    let v4_per_row = params.cols >> 2u;
    let row_base = n * v16_per_row;

    let m1 = min(m0 + 1u, M - 1u);
    let m2 = min(m0 + 2u, M - 1u);
    let m3 = min(m0 + 3u, M - 1u);
    let xb0 = m0 * v4_per_row;
    let xb1 = m1 * v4_per_row;
    let xb2 = m2 * v4_per_row;
    let xb3 = m3 * v4_per_row;

    var a0: vec4<f32> = vec4<f32>(0.0);
    var a1: vec4<f32> = vec4<f32>(0.0);
    var a2: vec4<f32> = vec4<f32>(0.0);
    var a3: vec4<f32> = vec4<f32>(0.0);

    for (var g: u32 = lane; g < v16_per_row; g = g + 32u) {
        let sm = sm_v4[row_base + g];
        let ex = ex_v2[row_base + g];
        let k0 = g << 2u;

        let w0 = decode4(sm.x, ex.x & 0xFFFFu, l0, l1, l2, l3);
        let w1 = decode4(sm.y, ex.x >> 16u,    l0, l1, l2, l3);
        let w2 = decode4(sm.z, ex.y & 0xFFFFu, l0, l1, l2, l3);
        let w3 = decode4(sm.w, ex.y >> 16u,    l0, l1, l2, l3);

        a0 = fma(w0, x_v4[xb0 + k0 + 0u], a0);
        a0 = fma(w1, x_v4[xb0 + k0 + 1u], a0);
        a0 = fma(w2, x_v4[xb0 + k0 + 2u], a0);
        a0 = fma(w3, x_v4[xb0 + k0 + 3u], a0);

        a1 = fma(w0, x_v4[xb1 + k0 + 0u], a1);
        a1 = fma(w1, x_v4[xb1 + k0 + 1u], a1);
        a1 = fma(w2, x_v4[xb1 + k0 + 2u], a1);
        a1 = fma(w3, x_v4[xb1 + k0 + 3u], a1);

        a2 = fma(w0, x_v4[xb2 + k0 + 0u], a2);
        a2 = fma(w1, x_v4[xb2 + k0 + 1u], a2);
        a2 = fma(w2, x_v4[xb2 + k0 + 2u], a2);
        a2 = fma(w3, x_v4[xb2 + k0 + 3u], a2);

        a3 = fma(w0, x_v4[xb3 + k0 + 0u], a3);
        a3 = fma(w1, x_v4[xb3 + k0 + 1u], a3);
        a3 = fma(w2, x_v4[xb3 + k0 + 2u], a3);
        a3 = fma(w3, x_v4[xb3 + k0 + 3u], a3);
    }

    var s0: f32 = (a0.x + a0.y) + (a0.z + a0.w);
    var s1: f32 = (a1.x + a1.y) + (a1.z + a1.w);
    var s2: f32 = (a2.x + a2.y) + (a2.z + a2.w);
    var s3: f32 = (a3.x + a3.y) + (a3.z + a3.w);

    let start = rowptr[n];
    let end = rowptr[n + 1u];
    for (var k: i32 = start + i32(lane); k < end; k = k + 32) {
        let c = u32(ecol[k]);
        let evk = ev[k];
        let v4i = c >> 2u;
        let sub = c & 3u;
        s0 = fma(evk, x_v4[xb0 + v4i][sub], s0);
        s1 = fma(evk, x_v4[xb1 + v4i][sub], s1);
        s2 = fma(evk, x_v4[xb2 + v4i][sub], s2);
        s3 = fma(evk, x_v4[xb3 + v4i][sub], s3);
    }

    s0 = subgroupAdd(s0);
    s1 = subgroupAdd(s1);
    s2 = subgroupAdd(s2);
    s3 = subgroupAdd(s3);

    if (lane == 0u) {
        y_mat[m0 * params.rows + n] = s0;
        if (m0 + 1u < M) { y_mat[(m0 + 1u) * params.rows + n] = s1; }
        if (m0 + 2u < M) { y_mat[(m0 + 2u) * params.rows + n] = s2; }
        if (m0 + 3u < M) { y_mat[(m0 + 3u) * params.rows + n] = s3; }
    }
}
"""


WGSL_P12_GEMM_PORTABLE = """
struct Params { rows: u32, cols: u32, lut0: u32, lut1: u32, lut2: u32, lut3: u32, m_dim: u32, _p1: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> sm_v4: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> ex_v2: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> rowptr: array<i32>;
@group(0) @binding(4) var<storage, read> ecol: array<i32>;
@group(0) @binding(5) var<storage, read> ev: array<f32>;
@group(0) @binding(6) var<storage, read> x_v4: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> y_mat: array<f32>;

const WG: u32 = 64u;
var<workgroup> sh_sum: array<vec4<f32>, 64>;

fn dec1(sm: u32, c: u32, l0: u32, l1: u32, l2: u32, l3: u32) -> f32 {
    let w = select(select(l0, l1, (c & 4u) != 0u), select(l2, l3, (c & 4u) != 0u), (c & 8u) != 0u);
    let e = (w >> ((c & 3u) << 3u)) & 0xFFu;
    return bitcast<f32>(((sm & 0x80u) << 24u) | (e << 23u) | ((sm & 0x7Fu) << 16u));
}

fn decode4(smw: u32, ex16: u32, l0: u32, l1: u32, l2: u32, l3: u32) -> vec4<f32> {
    return vec4<f32>(
        dec1(smw & 0xFFu,          ex16 & 0xFu,         l0, l1, l2, l3),
        dec1((smw >> 8u) & 0xFFu,  (ex16 >> 4u) & 0xFu, l0, l1, l2, l3),
        dec1((smw >> 16u) & 0xFFu, (ex16 >> 8u) & 0xFu, l0, l1, l2, l3),
        dec1(smw >> 24u,           ex16 >> 12u,         l0, l1, l2, l3),
    );
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let n = wid.z * grid.x + wid.x;
    let m0 = wid.y * 4u;
    if (n >= params.rows || m0 >= params.m_dim) { return; }
    let tid = lid.x;
    let M = params.m_dim;
    let l0 = params.lut0; let l1 = params.lut1; let l2 = params.lut2; let l3 = params.lut3;

    let v16_per_row = params.cols >> 4u;
    let v4_per_row = params.cols >> 2u;
    let row_base = n * v16_per_row;

    let m1 = min(m0 + 1u, M - 1u);
    let m2 = min(m0 + 2u, M - 1u);
    let m3 = min(m0 + 3u, M - 1u);
    let xb0 = m0 * v4_per_row;
    let xb1 = m1 * v4_per_row;
    let xb2 = m2 * v4_per_row;
    let xb3 = m3 * v4_per_row;

    var a0: vec4<f32> = vec4<f32>(0.0);
    var a1: vec4<f32> = vec4<f32>(0.0);
    var a2: vec4<f32> = vec4<f32>(0.0);
    var a3: vec4<f32> = vec4<f32>(0.0);

    for (var g: u32 = tid; g < v16_per_row; g = g + WG) {
        let sm = sm_v4[row_base + g];
        let ex = ex_v2[row_base + g];
        let k0 = g << 2u;

        let w0 = decode4(sm.x, ex.x & 0xFFFFu, l0, l1, l2, l3);
        let w1 = decode4(sm.y, ex.x >> 16u,    l0, l1, l2, l3);
        let w2 = decode4(sm.z, ex.y & 0xFFFFu, l0, l1, l2, l3);
        let w3 = decode4(sm.w, ex.y >> 16u,    l0, l1, l2, l3);

        a0 = fma(w0, x_v4[xb0 + k0 + 0u], a0);
        a0 = fma(w1, x_v4[xb0 + k0 + 1u], a0);
        a0 = fma(w2, x_v4[xb0 + k0 + 2u], a0);
        a0 = fma(w3, x_v4[xb0 + k0 + 3u], a0);

        a1 = fma(w0, x_v4[xb1 + k0 + 0u], a1);
        a1 = fma(w1, x_v4[xb1 + k0 + 1u], a1);
        a1 = fma(w2, x_v4[xb1 + k0 + 2u], a1);
        a1 = fma(w3, x_v4[xb1 + k0 + 3u], a1);

        a2 = fma(w0, x_v4[xb2 + k0 + 0u], a2);
        a2 = fma(w1, x_v4[xb2 + k0 + 1u], a2);
        a2 = fma(w2, x_v4[xb2 + k0 + 2u], a2);
        a2 = fma(w3, x_v4[xb2 + k0 + 3u], a2);

        a3 = fma(w0, x_v4[xb3 + k0 + 0u], a3);
        a3 = fma(w1, x_v4[xb3 + k0 + 1u], a3);
        a3 = fma(w2, x_v4[xb3 + k0 + 2u], a3);
        a3 = fma(w3, x_v4[xb3 + k0 + 3u], a3);
    }

    var s = vec4<f32>(
        (a0.x + a0.y) + (a0.z + a0.w),
        (a1.x + a1.y) + (a1.z + a1.w),
        (a2.x + a2.y) + (a2.z + a2.w),
        (a3.x + a3.y) + (a3.z + a3.w),
    );

    let start = rowptr[n];
    let end = rowptr[n + 1u];
    for (var k: i32 = start + i32(tid); k < end; k = k + i32(WG)) {
        let c = u32(ecol[k]);
        let evk = ev[k];
        let v4i = c >> 2u;
        let sub = c & 3u;
        s.x = fma(evk, x_v4[xb0 + v4i][sub], s.x);
        s.y = fma(evk, x_v4[xb1 + v4i][sub], s.y);
        s.z = fma(evk, x_v4[xb2 + v4i][sub], s.z);
        s.w = fma(evk, x_v4[xb3 + v4i][sub], s.w);
    }

    sh_sum[tid] = s;
    workgroupBarrier();
    var stride: u32 = WG >> 1u;
    while (stride > 0u) {
        if (tid < stride) { sh_sum[tid] = sh_sum[tid] + sh_sum[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        let res = sh_sum[0];
        y_mat[m0 * params.rows + n] = res.x;
        if (m0 + 1u < M) { y_mat[(m0 + 1u) * params.rows + n] = res.y; }
        if (m0 + 2u < M) { y_mat[(m0 + 2u) * params.rows + n] = res.z; }
        if (m0 + 3u < M) { y_mat[(m0 + 3u) * params.rows + n] = res.w; }
    }
}
"""


def _compute_inputs(p, x, ndim):
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != ndim or x.shape[-1] != p.cols or not x.size:
        raise ValueError(f"Expected a nonempty rank-{ndim} input ending in {p.cols} columns")
    if p.cols % 16 == 0:
        return p, x
    # Both shaders load 16 weights at once. Keep CSR column indices and
    # the public layout intact. Code 15 with no CSR entry represents zero.
    padded = replace(p, cols=p.cols + 8,
                     sm=np.pad(p.sm, ((0, 0), (0, 8))),
                     ex=np.pad(p.ex, ((0, 0), (0, 4)), constant_values=0xff))
    return padded, np.pad(x, [(0, 0)] * (ndim - 1) + [(0, 8)])


def _unpack_grid(items, limit):
    groups = (items + 63) // 64
    height = (groups + limit - 1) // limit
    if height > limit:
        raise ValueError("Unpack exceeds the two-dimensional dispatch limit")
    return (groups + height - 1) // height, height, 1


class P12VulkanRuntime:
    def __init__(self, device_kind: Literal["auto", "gpu", "cpu"] = "auto"):
        adapters = [a for a in wgpu.gpu.enumerate_adapters_sync() if a.info["backend_type"] in ("Vulkan", "Metal")]
        if device_kind == "cpu":
            chosen = [a for a in adapters if a.info["adapter_type"] == "CPU"]
        elif device_kind == "gpu":
            chosen = [a for a in adapters if a.info["adapter_type"] in ("DiscreteGPU", "IntegratedGPU")]
        else:
            chosen = adapters
        if not chosen:
            raise RuntimeError(f"No matching Vulkan/Metal adapter for device_kind={device_kind}")
        self.adapter = chosen[0]
        self.info = dict(self.adapter.info)
        self.use_subgroup = (
            "subgroup" in self.adapter.features
            and self.info["adapter_type"] != "CPU"
        )
        req_feat = ["subgroup"] if self.use_subgroup else []
        lim = self.adapter.limits
        req_lim = {}
        for k in ("max-storage-buffer-binding-size", "max-buffer-size"):
            if k in lim:
                req_lim[k] = min(lim[k], 1 << 30)
        self.device = self.adapter.request_device_sync(required_features=req_feat, required_limits=req_lim)

        mod_unpack = self.device.create_shader_module(code=WGSL_UNPACK)
        self.pipe_unpack_dense = self.device.create_compute_pipeline(
            layout="auto", compute={"module": mod_unpack, "entry_point": "main_dense"}
        )
        self.pipe_unpack_esc = self.device.create_compute_pipeline(
            layout="auto", compute={"module": mod_unpack, "entry_point": "main_escapes"}
        )
        self._unpack_limit = self.device.limits["max-compute-workgroups-per-dimension"]
        if self.use_subgroup:
            try:
                self._build_math_pipelines()
                if self._check_subgroup_math():
                    return
            except wgpu.GPUValidationError:
                # An advertised feature may fail to compile on this driver.
                pass
            self.use_subgroup = False
        self._build_math_pipelines()

    def _check_subgroup_math(self):
        # Width ranges do not identify the active lanes. Exercise the actual
        # pipelines with four distinct rows plus a partial workgroup.
        w = np.broadcast_to(np.arange(1, 6, dtype=np.float32)[:, None], (5, 512)).copy()
        words = f32_to_bf16_u16(w)
        packed = pack_bf16_p12(words)
        x = np.ones(512, dtype=np.float32)
        expected = w[:, 0] * x.size
        batch = np.arange(1, 6, dtype=np.float32)[:, None]
        return (np.array_equal(self.gemv_p12(packed, x)[0], expected)
                and np.array_equal(self.gemv_bf16(words, x)[0], expected)
                and np.array_equal(self.gemm_p12(packed, batch * x)[0], batch * expected))

    def _build_math_pipelines(self):
        mod_gemv = self.device.create_shader_module(
            code=WGSL_P12_GEMV_SUBGROUP if self.use_subgroup else WGSL_P12_GEMV_PORTABLE
        )
        self.pipe_p12_gemv = self.device.create_compute_pipeline(
            layout="auto", compute={"module": mod_gemv, "entry_point": "main"}
        )
        mod_bf16 = self.device.create_shader_module(
            code=WGSL_BF16_GEMV_SUBGROUP if self.use_subgroup else WGSL_BF16_GEMV_PORTABLE
        )
        self.pipe_bf16_gemv = self.device.create_compute_pipeline(
            layout="auto", compute={"module": mod_bf16, "entry_point": "main"}
        )
        mod_gemm = self.device.create_shader_module(
            code=WGSL_P12_GEMM_SUBGROUP if self.use_subgroup else WGSL_P12_GEMM_PORTABLE
        )
        self.pipe_p12_gemm = self.device.create_compute_pipeline(
            layout="auto", compute={"module": mod_gemm, "entry_point": "main"}
        )

    def _make_buf(self, arr: np.ndarray, usage: int):
        raw = memoryview(np.ascontiguousarray(arr)).cast("B")
        nbytes = max(4, (len(raw) + 3) & ~3)
        if nbytes != len(raw):
            padded = bytearray(nbytes)
            padded[:len(raw)] = raw
            raw = memoryview(padded)
        return self.device.create_buffer_with_data(data=raw, usage=usage)

    def _params_buf(self, p: P12Packed):
        lut_u32 = p.exp_lut.view(np.uint32)
        data = struct.pack("<8I", p.rows, p.cols, int(lut_u32[0]), int(lut_u32[1]),
                           int(lut_u32[2]), int(lut_u32[3]), 0, 0)
        return self.device.create_buffer_with_data(data=data, usage=wgpu.BufferUsage.UNIFORM)

    def unpack(self, p: P12Packed) -> np.ndarray:
        u_ro = wgpu.BufferUsage.STORAGE
        b_params = self._params_buf(p)
        b_sm = self._make_buf(p.sm, u_ro)
        b_ex = self._make_buf(p.ex, u_ro)
        b_rp = self._make_buf(p.rowptr, u_ro)
        b_ec = self._make_buf(p.ecol, u_ro)
        b_ev = self._make_buf(p.ev, u_ro)
        b_out = self.device.create_buffer(
            size=p.rows * p.cols * 2,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
        )
        bg_dense = self.device.create_bind_group(
            layout=self.pipe_unpack_dense.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": b_params}},
                {"binding": 1, "resource": {"buffer": b_sm}},
                {"binding": 2, "resource": {"buffer": b_ex}},
                {"binding": 6, "resource": {"buffer": b_out}},
            ],
        )
        bg_esc = self.device.create_bind_group(
            layout=self.pipe_unpack_esc.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": b_params}},
                {"binding": 3, "resource": {"buffer": b_rp}},
                {"binding": 4, "resource": {"buffer": b_ec}},
                {"binding": 5, "resource": {"buffer": b_ev}},
                {"binding": 6, "resource": {"buffer": b_out}},
            ],
        )
        enc = self.device.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(self.pipe_unpack_dense)
        cp.set_bind_group(0, bg_dense)
        total_grps = p.rows * (p.cols >> 3)
        cp.dispatch_workgroups(*_unpack_grid(total_grps, self._unpack_limit))
        if p.nnz > 0:
            cp.set_pipeline(self.pipe_unpack_esc)
            cp.set_bind_group(0, bg_esc)
            cp.dispatch_workgroups(*_unpack_grid(p.rows, self._unpack_limit))
        cp.end()
        self.device.queue.submit([enc.finish()])
        out_bytes = self.device.queue.read_buffer(b_out)
        return np.frombuffer(out_bytes, dtype=np.uint16).reshape(p.rows, p.cols).copy()

    def gemv_p12(self, p: P12Packed, x: np.ndarray, iters: int = 1, warmup: int = 0):
        p, x_f32 = _compute_inputs(p, x, 1)
        u_ro = wgpu.BufferUsage.STORAGE
        b_params = self._params_buf(p)
        b_sm = self._make_buf(p.sm, u_ro)
        b_ex = self._make_buf(p.ex, u_ro)
        b_rp = self._make_buf(p.rowptr, u_ro)
        b_ec = self._make_buf(p.ecol, u_ro)
        b_ev = self._make_buf(p.ev, u_ro)
        b_x = self._make_buf(x_f32, u_ro)
        b_y = self.device.create_buffer(
            size=p.rows * 4,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
        )
        bg = self.device.create_bind_group(
            layout=self.pipe_p12_gemv.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": b_params}},
                {"binding": 1, "resource": {"buffer": b_sm}},
                {"binding": 2, "resource": {"buffer": b_ex}},
                {"binding": 3, "resource": {"buffer": b_rp}},
                {"binding": 4, "resource": {"buffer": b_ec}},
                {"binding": 5, "resource": {"buffer": b_ev}},
                {"binding": 6, "resource": {"buffer": b_x}},
                {"binding": 7, "resource": {"buffer": b_y}},
            ],
        )
        n_wg = (p.rows + 3) // 4 if self.use_subgroup else p.rows
        wg_x, wg_y = _dispatch_2d(n_wg)

        def run_n(n):
            enc = self.device.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(self.pipe_p12_gemv)
            cp.set_bind_group(0, bg)
            for _ in range(n):
                cp.dispatch_workgroups(wg_x, wg_y, 1)
            cp.end()
            self.device.queue.submit([enc.finish()])
            return self.device.queue.read_buffer(b_y)

        if warmup > 0:
            run_n(warmup)
        t0 = time.perf_counter()
        out_bytes = run_n(iters)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, iters)
        return np.frombuffer(out_bytes, dtype=np.float32).copy(), elapsed_ms

    def gemv_bf16(self, bf16_u16: np.ndarray, x: np.ndarray, iters: int = 1, warmup: int = 0):
        rows, cols = bf16_u16.shape
        x_f32 = np.ascontiguousarray(x, dtype=np.float32)
        if not rows or not cols or cols % 8 or x_f32.shape != (cols,):
            raise ValueError("Expected a nonempty BF16 matrix with 8-column alignment and a matching vector")
        u_ro = wgpu.BufferUsage.STORAGE
        b_params = self.device.create_buffer_with_data(
            data=struct.pack("<4I", rows, cols, 0, 0), usage=wgpu.BufferUsage.UNIFORM
        )
        b_w = self._make_buf(bf16_u16, u_ro)
        b_x = self._make_buf(x_f32, u_ro)
        b_y = self.device.create_buffer(
            size=rows * 4,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
        )
        bg = self.device.create_bind_group(
            layout=self.pipe_bf16_gemv.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": b_params}},
                {"binding": 1, "resource": {"buffer": b_w}},
                {"binding": 2, "resource": {"buffer": b_x}},
                {"binding": 3, "resource": {"buffer": b_y}},
            ],
        )
        n_wg = (rows + 3) // 4 if self.use_subgroup else rows
        wg_x, wg_y = _dispatch_2d(n_wg)

        def run_n(n):
            enc = self.device.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(self.pipe_bf16_gemv)
            cp.set_bind_group(0, bg)
            for _ in range(n):
                cp.dispatch_workgroups(wg_x, wg_y, 1)
            cp.end()
            self.device.queue.submit([enc.finish()])
            return self.device.queue.read_buffer(b_y)

        if warmup > 0:
            run_n(warmup)
        t0 = time.perf_counter()
        out_bytes = run_n(iters)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, iters)
        return np.frombuffer(out_bytes, dtype=np.float32).copy(), elapsed_ms

    def gemm_p12(self, p: P12Packed, x: np.ndarray, iters: int = 1, warmup: int = 0):
        """Compute Y[M, N] = X[M, K] @ W[N, K]^T using TM=4 tiled fused p12 GEMM shader."""
        p, x_f32 = _compute_inputs(p, x, 2)
        m_dim = int(x_f32.shape[0])
        u_ro = wgpu.BufferUsage.STORAGE
        lut_u32 = p.exp_lut.view(np.uint32)
        b_params = self.device.create_buffer_with_data(
            data=struct.pack("<8I", p.rows, p.cols, int(lut_u32[0]), int(lut_u32[1]),
                             int(lut_u32[2]), int(lut_u32[3]), m_dim, 0),
            usage=wgpu.BufferUsage.UNIFORM,
        )
        b_sm = self._make_buf(p.sm, u_ro)
        b_ex = self._make_buf(p.ex, u_ro)
        b_rp = self._make_buf(p.rowptr, u_ro)
        b_ec = self._make_buf(p.ecol, u_ro)
        b_ev = self._make_buf(p.ev, u_ro)
        b_x = self._make_buf(x_f32, u_ro)
        b_y = self.device.create_buffer(
            size=m_dim * p.rows * 4,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
        )
        bg = self.device.create_bind_group(
            layout=self.pipe_p12_gemm.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": b_params}},
                {"binding": 1, "resource": {"buffer": b_sm}},
                {"binding": 2, "resource": {"buffer": b_ex}},
                {"binding": 3, "resource": {"buffer": b_rp}},
                {"binding": 4, "resource": {"buffer": b_ec}},
                {"binding": 5, "resource": {"buffer": b_ev}},
                {"binding": 6, "resource": {"buffer": b_x}},
                {"binding": 7, "resource": {"buffer": b_y}},
            ],
        )
        n_wg_rows = (p.rows + 3) // 4 if self.use_subgroup else p.rows
        wg_x, wg_z = _dispatch_2d(n_wg_rows)
        wg_y = (m_dim + 3) // 4

        def run_n(n):
            enc = self.device.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(self.pipe_p12_gemm)
            cp.set_bind_group(0, bg)
            for _ in range(n):
                cp.dispatch_workgroups(wg_x, wg_y, wg_z)
            cp.end()
            self.device.queue.submit([enc.finish()])
            return self.device.queue.read_buffer(b_y)

        if warmup > 0:
            run_n(warmup)
        t0 = time.perf_counter()
        out_bytes = run_n(iters)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, iters)
        return np.frombuffer(out_bytes, dtype=np.float32).reshape(m_dim, p.rows).copy(), elapsed_ms
