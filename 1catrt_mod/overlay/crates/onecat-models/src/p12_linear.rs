//! LLM-Fold12 P12 linear forward helpers (extracted overlay).
use std::ffi::c_void;
use anyhow::Result;
use onecat_ops::{OnecatStream, Session, OnecatGemmP12Desc, linear as ops_linear};
use crate::linear_weight::LinearWeight;

impl LinearWeight {
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_p12_split4(
        &self,
        sess: &Session,
        input: *const c_void,
        out0: *mut c_void,
        out1: *mut c_void,
        out2: *mut c_void,
        out3: *mut c_void,
        d0: i32,
        d1: i32,
        d2: i32,
        d3: i32,
        m: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Self::P12 {
            sm, ex, exp_lut, rowptr, ecol, eval, num_escapes, n, k,
        } = *self else {
            return Ok(false);
        };
        if !(2..=8).contains(&m)
            || (k & 127) != 0
            || (d0 & 7) != 0
            || (d1 & 7) != 0
            || (d2 & 7) != 0
            || (d3 & 7) != 0
            || (d0 + d1 + d2 + d3) != n
        {
            return Ok(false);
        }
        ops_linear::gemm_p12_split4(
            sess,
            &OnecatGemmP12Desc {
                input,
                sm: sm.as_ptr(),
                ex: ex.as_ptr(),
                exp_lut: exp_lut.as_ptr(),
                rowptr: rowptr.as_ptr(),
                ecol: ecol.as_ptr(),
                eval: eval.as_ptr(),
                bias: std::ptr::null(),
                output: std::ptr::null_mut(),
                workspace: std::ptr::null_mut(),
                workspace_bytes: 0,
                m,
                n,
                k,
                num_escapes,
                dp_slot0: [std::ptr::null_mut(); 3],
                dp_slot1: [std::ptr::null_mut(); 3],
                dp_push_gen: std::ptr::null(),
                dp_world_size: 0,
            },
            out0, out1, out2, out3, d0, d1, d2, d3, stream,
        )?;
        Ok(true)
    }

    pub fn forward_p12_swiglu(
        &self,
        sess: &Session,
        input: *const c_void,
        out_mid: *mut c_void,
        inter_local: i32,
        m: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Self::P12 {
            sm, ex, exp_lut, rowptr, ecol, eval, num_escapes, n, k,
        } = *self else {
            return Ok(false);
        };
        if !(2..=8).contains(&m) || (k & 127) != 0 || (inter_local & 7) != 0 || n != 2 * inter_local {
            return Ok(false);
        }
        ops_linear::gemm_p12_swiglu(
            sess,
            &OnecatGemmP12Desc {
                input,
                sm: sm.as_ptr(),
                ex: ex.as_ptr(),
                exp_lut: exp_lut.as_ptr(),
                rowptr: rowptr.as_ptr(),
                ecol: ecol.as_ptr(),
                eval: eval.as_ptr(),
                bias: std::ptr::null(),
                output: std::ptr::null_mut(),
                workspace: std::ptr::null_mut(),
                workspace_bytes: 0,
                m,
                n,
                k,
                num_escapes,
                dp_slot0: [std::ptr::null_mut(); 3],
                dp_slot1: [std::ptr::null_mut(); 3],
                dp_push_gen: std::ptr::null(),
                dp_world_size: 0,
            },
            out_mid,
            inter_local,
            stream,
        )?;
        Ok(true)
    }

    pub fn forward_p12_geglu(
        &self,
        sess: &Session,
        input: *const c_void,
        out_mid: *mut c_void,
        inter_local: i32,
        m: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Self::P12 {
            sm, ex, exp_lut, rowptr, ecol, eval, num_escapes, n, k,
        } = *self else {
            return Ok(false);
        };
        if !(6..=8).contains(&m) || (k & 127) != 0 || (inter_local & 7) != 0 || n != 2 * inter_local {
            return Ok(false);
        }
        ops_linear::gemm_p12_geglu(
            sess,
            &OnecatGemmP12Desc {
                input,
                sm: sm.as_ptr(),
                ex: ex.as_ptr(),
                exp_lut: exp_lut.as_ptr(),
                rowptr: rowptr.as_ptr(),
                ecol: ecol.as_ptr(),
                eval: eval.as_ptr(),
                bias: std::ptr::null(),
                output: std::ptr::null_mut(),
                workspace: std::ptr::null_mut(),
                workspace_bytes: 0,
                m,
                n,
                k,
                num_escapes,
                dp_slot0: [std::ptr::null_mut(); 3],
                dp_slot1: [std::ptr::null_mut(); 3],
                dp_push_gen: std::ptr::null(),
                dp_world_size: 0,
            },
            out_mid,
            inter_local,
            stream,
        )?;
        Ok(true)
    }

    pub fn forward_p12_direct_push(
        &self,
        sess: &Session,
        input: *const c_void,
        output: *mut c_void,
        m: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        mb: &onecat_ops::DirectPushMailbox,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Self::P12 {
            sm, ex, exp_lut, rowptr, ecol, eval, num_escapes, n, k,
        } = *self else {
            return Ok(false);
        };
        if (n & 7) != 0 || (mb.world_size != 2 && mb.world_size != 4) {
            return Ok(false);
        }
        ops_linear::gemm_p12(
            sess,
            &OnecatGemmP12Desc {
                input,
                sm: sm.as_ptr(),
                ex: ex.as_ptr(),
                exp_lut: exp_lut.as_ptr(),
                rowptr: rowptr.as_ptr(),
                ecol: ecol.as_ptr(),
                eval: eval.as_ptr(),
                bias: std::ptr::null(),
                output,
                workspace,
                workspace_bytes,
                m,
                n,
                k,
                num_escapes,
                dp_slot0: [mb.slot0[0].as_mut_ptr(), mb.slot0[1].as_mut_ptr(), mb.slot0[2].as_mut_ptr()],
                dp_slot1: [mb.slot1[0].as_mut_ptr(), mb.slot1[1].as_mut_ptr(), mb.slot1[2].as_mut_ptr()],
                dp_push_gen: mb.push_gen.as_ptr(),
                dp_world_size: mb.world_size,
            },
            stream,
        )?;
        Ok(true)
    }

}
