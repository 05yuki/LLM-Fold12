//! LLM-Fold12 P12 & host-mapped FFI bindings (extracted overlay).
use std::ffi::c_void;
use super::ffi::{OnecatMoeActivation, OnecatSession, OnecatStatus, OnecatStream};

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatGemmP12Desc {
    pub input: *const c_void,
    pub sm: *const c_void,
    pub ex: *const c_void,
    pub exp_lut: *const c_void,
    pub rowptr: *const c_void,
    pub ecol: *const c_void,
    pub eval: *const c_void,
    pub bias: *const c_void,
    pub output: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_bytes: usize,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub num_escapes: i32,
    pub dp_slot0: [*mut c_void; 3],
    pub dp_slot1: [*mut c_void; 3],
    pub dp_push_gen: *const c_void,
    pub dp_world_size: i32,
}

impl Default for OnecatGemmP12Desc {
    fn default() -> Self {
        Self {
            input: std::ptr::null(),
            sm: std::ptr::null(),
            ex: std::ptr::null(),
            exp_lut: std::ptr::null(),
            rowptr: std::ptr::null(),
            ecol: std::ptr::null(),
            eval: std::ptr::null(),
            bias: std::ptr::null(),
            output: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_bytes: 0,
            m: 0,
            n: 0,
            k: 0,
            num_escapes: 0,
            dp_slot0: [std::ptr::null_mut(); 3],
            dp_slot1: [std::ptr::null_mut(); 3],
            dp_push_gen: std::ptr::null(),
            dp_world_size: 0,
        }
    }
}

unsafe extern "C" {
    pub fn onecat_host_alloc_mapped(
        bytes: usize,
        host_out: *mut *mut c_void,
        dev_out: *mut *mut c_void,
    ) -> OnecatStatus;
    pub fn onecat_host_free_mapped(host_ptr: *mut c_void) -> OnecatStatus;
    pub fn onecat_gemm_p12(
        sess: OnecatSession,
        desc: *const OnecatGemmP12Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gemm_p12_split4(
        sess: OnecatSession,
        desc: *const OnecatGemmP12Desc,
        out0: *mut ::std::os::raw::c_void,
        out1: *mut ::std::os::raw::c_void,
        out2: *mut ::std::os::raw::c_void,
        out3: *mut ::std::os::raw::c_void,
        d0: i32,
        d1: i32,
        d2: i32,
        d3: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gemm_p12_swiglu(
        sess: OnecatSession,
        desc: *const OnecatGemmP12Desc,
        out_mid: *mut ::std::os::raw::c_void,
        inter_local: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
    pub fn onecat_gemm_p12_geglu(
        sess: OnecatSession,
        desc: *const OnecatGemmP12Desc,
        out_mid: *mut ::std::os::raw::c_void,
        inter_local: i32,
        stream: OnecatStream,
    ) -> OnecatStatus;
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OnecatMoeP12Desc {
    pub hidden_states: *const ::std::os::raw::c_void,
    pub w13_sm: *const ::std::os::raw::c_void,
    pub w13_ex: *const ::std::os::raw::c_void,
    pub w13_luts: *const ::std::os::raw::c_void,
    pub w13_rowptr: *const ::std::os::raw::c_void,
    pub w13_ecol: *const ::std::os::raw::c_void,
    pub w13_eval: *const ::std::os::raw::c_void,
    pub w2_sm: *const ::std::os::raw::c_void,
    pub w2_ex: *const ::std::os::raw::c_void,
    pub w2_luts: *const ::std::os::raw::c_void,
    pub w2_rowptr: *const ::std::os::raw::c_void,
    pub w2_ecol: *const ::std::os::raw::c_void,
    pub w2_eval: *const ::std::os::raw::c_void,
    pub expert_ids: *const i32,
    pub expert_weights: *const f32,
    pub per_expert_scale: *const f32,
    pub output: *mut ::std::os::raw::c_void,
    pub workspace: *mut ::std::os::raw::c_void,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub activation: OnecatMoeActivation,
}
unsafe extern "C" {
    pub fn onecat_moe_p12_forward(
        sess: OnecatSession,
        desc: *const OnecatMoeP12Desc,
        stream: OnecatStream,
    ) -> OnecatStatus;
}
