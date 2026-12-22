//! LLM-Fold12 CUDA VMM hybrid host+device allocation (extracted overlay).
use std::ffi::c_void;
use std::ptr;
use crate::{DeviceBuffer, Result, Session, check, ffi};

#[derive(Debug, Clone, Copy)]
pub(crate) struct VmmHandles {
    pub(crate) va: u64,
    pub(crate) total_aligned: usize,
    pub(crate) dev_handle: u64,
    pub(crate) host_handle: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuMemLocation {
    loc_type: i32,
    id: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuMemAllocationProp {
    alloc_type: i32,
    requested_handle_types: i32,
    location: CuMemLocation,
    win32_handle_meta_data: *mut c_void,
    alloc_flags: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuMemAccessDesc {
    location: CuMemLocation,
    flags: i32,
}

pub(crate) struct CuVmmApi {
    reserve: unsafe extern "C" fn(*mut u64, usize, usize, u64, u64) -> i32,
    pub(crate) free_va: unsafe extern "C" fn(u64, usize) -> i32,
    create: unsafe extern "C" fn(*mut u64, usize, *const CuMemAllocationProp, u64) -> i32,
    pub(crate) release: unsafe extern "C" fn(u64) -> i32,
    map: unsafe extern "C" fn(u64, usize, usize, u64, u64) -> i32,
    pub(crate) unmap: unsafe extern "C" fn(u64, usize) -> i32,
    set_access: unsafe extern "C" fn(u64, usize, *const CuMemAccessDesc, usize) -> i32,
    memset_d8: unsafe extern "C" fn(u64, u8, usize) -> i32,
}

pub(crate) fn cu_vmm_api() -> Option<&'static CuVmmApi> {
    use std::sync::OnceLock;
    static API: OnceLock<Option<CuVmmApi>> = OnceLock::new();
    API.get_or_init(|| unsafe {
        unsafe extern "C" {
            fn dlopen(filename: *const std::ffi::c_char, flags: i32) -> *mut c_void;
            fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
        }
        let h = dlopen(c"libcuda.so.1".as_ptr(), 2 /* RTLD_NOW */);
        if h.is_null() {
            return None;
        }
        macro_rules! sym {
            ($name:literal) => {{
                let p = dlsym(h, $name.as_ptr());
                if p.is_null() {
                    return None;
                }
                std::mem::transmute(p)
            }};
        }
        Some(CuVmmApi {
            reserve: sym!(c"cuMemAddressReserve"),
            free_va: sym!(c"cuMemAddressFree"),
            create: sym!(c"cuMemCreate"),
            release: sym!(c"cuMemRelease"),
            map: sym!(c"cuMemMap"),
            unmap: sym!(c"cuMemUnmap"),
            set_access: sym!(c"cuMemSetAccess"),
            memset_d8: sym!(c"cuMemsetD8_v2"),
        })
    })
    .as_ref()
}


impl DeviceBuffer {
    pub fn alloc_host_mapped_zeroed(sess: &Session, nbytes: usize) -> Result<Self> {
        if nbytes == 0 {
            return Ok(Self {
                sess_raw: sess.raw(),
                ptr: ptr::null_mut(),
                host_ptr: ptr::null_mut(),
                vmm: None,
                nbytes: 0,
            });
        }
        let mut h: *mut c_void = ptr::null_mut();
        let mut d: *mut c_void = ptr::null_mut();
        check(unsafe { ffi::onecat_host_alloc_mapped(nbytes, &mut h, &mut d) })?;
        unsafe { ptr::write_bytes(h as *mut u8, 0, nbytes) };
        Ok(Self {
            sess_raw: sess.raw(),
            ptr: d,
            host_ptr: h,
            vmm: None,
            nbytes,
        })
    }


    /// Allocates a single contiguous CUDA virtual address whose first `gpu_prefix_bytes`
    /// (rounded up to 2 MiB) are backed by GPU HBM and the remainder by pinned host RAM.
    /// Falls back to pure `alloc_host_mapped_zeroed` if VMM or GPU prefix alloc is unavailable.
    #[track_caller]
    pub fn alloc_hybrid_vmm_zeroed(
        sess: &Session,
        nbytes: usize,
        gpu_prefix_bytes: usize,
    ) -> Result<Self> {
        if nbytes == 0 || gpu_prefix_bytes == 0 {
            return Self::alloc_host_mapped_zeroed(sess, nbytes);
        }
        let Some(api) = cu_vmm_api() else {
            return Self::alloc_host_mapped_zeroed(sess, nbytes);
        };
        let gran: usize = 2 * 1024 * 1024;
        let total_aligned = (nbytes + gran - 1) & !(gran - 1);
        let gpu_bytes = ((gpu_prefix_bytes.min(total_aligned)) + gran - 1) & !(gran - 1);
        let host_bytes = total_aligned - gpu_bytes;
        let dev_id = sess.device_id();

        unsafe {
            let mut va: u64 = 0;
            if (api.reserve)(&mut va, total_aligned, gran, 0, 0) != 0 {
                return Self::alloc_host_mapped_zeroed(sess, nbytes);
            }
            let prop_dev = CuMemAllocationProp {
                alloc_type: 1,
                requested_handle_types: 0,
                location: CuMemLocation { loc_type: 1, id: dev_id },
                win32_handle_meta_data: ptr::null_mut(),
                alloc_flags: [0; 16],
            };
            let mut h_dev: u64 = 0;
            if (api.create)(&mut h_dev, gpu_bytes, &prop_dev, 0) != 0 {
                (api.free_va)(va, total_aligned);
                return Self::alloc_host_mapped_zeroed(sess, nbytes);
            }
            let mut h_host: u64 = 0;
            if host_bytes > 0 {
                let prop_host = CuMemAllocationProp {
                    alloc_type: 1,
                    requested_handle_types: 0,
                    location: CuMemLocation { loc_type: 2, id: 0 },
                    win32_handle_meta_data: ptr::null_mut(),
                    alloc_flags: [0; 16],
                };
                if (api.create)(&mut h_host, host_bytes, &prop_host, 0) != 0 {
                    (api.release)(h_dev);
                    (api.free_va)(va, total_aligned);
                    return Self::alloc_host_mapped_zeroed(sess, nbytes);
                }
            }
            if (api.map)(va, gpu_bytes, 0, h_dev, 0) != 0 {
                if h_host != 0 { (api.release)(h_host); }
                (api.release)(h_dev);
                (api.free_va)(va, total_aligned);
                return Self::alloc_host_mapped_zeroed(sess, nbytes);
            }
            if host_bytes > 0 && (api.map)(va + gpu_bytes as u64, host_bytes, 0, h_host, 0) != 0 {
                (api.unmap)(va, gpu_bytes);
                (api.release)(h_host);
                (api.release)(h_dev);
                (api.free_va)(va, total_aligned);
                return Self::alloc_host_mapped_zeroed(sess, nbytes);
            }
            let ad = CuMemAccessDesc {
                location: CuMemLocation { loc_type: 1, id: dev_id },
                flags: 3,
            };
            if (api.set_access)(va, total_aligned, &ad, 1) != 0 {
                (api.unmap)(va, total_aligned);
                if h_host != 0 { (api.release)(h_host); }
                (api.release)(h_dev);
                (api.free_va)(va, total_aligned);
                return Self::alloc_host_mapped_zeroed(sess, nbytes);
            }
            let _ = (api.memset_d8)(va, 0, nbytes);
            Ok(Self {
                sess_raw: sess.raw(),
                ptr: va as *mut c_void,
                host_ptr: ptr::null_mut(),
                vmm: Some(VmmHandles {
                    va,
                    total_aligned,
                    dev_handle: h_dev,
                    host_handle: h_host,
                }),
                nbytes,
            })
        }
    }

    #[inline]
    pub fn host_ptr(&self) -> *mut c_void {
        self.host_ptr
    }

}
