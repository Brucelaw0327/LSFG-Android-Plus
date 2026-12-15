//! C ABI wrappers for the Android C++ callers (replaces the C++ framegen
//! public API from public/lsfg_3_1.hpp / lsfg_3_1p.hpp).
//!
//! Functions return 0 on success and nonzero on error; the error message is
//! available via lsfg_get_last_error() (thread-local, valid until next error).

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr, CString};

use ash::vk;

use crate::core::set_pipeline_cache_path;
use crate::error::CoreError;

pub type ShaderLoaderCb = unsafe extern "C" fn(
    name: *const c_char,
    out_len: *mut usize,
    user_data: *mut c_void,
) -> *const u8;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(message: &str) {
    let clean = message.replace('\0', " ");
    let cstr = CString::new(clean).unwrap_or_else(|_| CString::new("error").unwrap());
    LAST_ERROR.with(|cell| *cell.borrow_mut() = cstr);
}

fn cstr_ptr(p: *const c_char) -> Option<String> {
    if p.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .ok()
        .map(|s| s.to_string())
}

/// Format error message for the C++ bridge. Must keep "error <code>" in the
/// text for Vulkan errors (the render loop searches for "error -4").
fn format_error(e: &CoreError) -> String {
    e.to_string()
}

fn status(res: Result<(), CoreError>) -> i32 {
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_last_error(&format_error(&e));
            1
        }
    }
}

fn make_loader(
    loader: Option<ShaderLoaderCb>,
    user_data: *mut c_void,
) -> impl Fn(&str) -> Vec<u8> + Send + Sync + 'static {
    let cb_addr = loader.map(|f| f as usize);
    let ud = user_data as usize;
    move |name: &str| -> Vec<u8> {
        let Some(addr) = cb_addr else {
            return Vec::new();
        };
        let f: ShaderLoaderCb = unsafe { std::mem::transmute(addr) };
        let cname = match CString::new(name) {
            Ok(c) => c,
            Err(_) => return Vec::new(),
        };
        let mut len: usize = 0;
        let ptr = unsafe { f(cname.as_ptr(), &mut len, ud as *mut c_void) };
        if ptr.is_null() || len == 0 {
            return Vec::new();
        }
        unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
    }
}

#[derive(Clone, Copy)]
enum Variant {
    V31,
    V31P,
}

fn initialize_impl(
    variant: Variant,
    device_uuid: u64,
    is_hdr: bool,
    flow_scale: f32,
    generation_count: u64,
    loader: Option<ShaderLoaderCb>,
    user_data: *mut c_void,
) -> i32 {
    let res = match variant {
        Variant::V31 => crate::v3_1::api::initialize(
            device_uuid,
            is_hdr,
            flow_scale,
            generation_count,
            make_loader(loader, user_data),
        ),
        Variant::V31P => crate::v3_1p::api::initialize(
            device_uuid,
            is_hdr,
            flow_scale,
            generation_count,
            make_loader(loader, user_data),
        ),
    };
    status(res)
}

fn create_context_impl(
    variant: Variant,
    in0: i32,
    in1: i32,
    out_n: *const i32,
    out_count: usize,
    width: u32,
    height: u32,
    format: i32,
) -> i32 {
    let out = if out_count == 0 || out_n.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(out_n, out_count) }.to_vec()
    };
    let extent = vk::Extent2D { width, height };
    let fmt = vk::Format::from_raw(format);
    let res = match variant {
        Variant::V31 => crate::v3_1::api::create_context(in0, in1, &out, extent, fmt),
        Variant::V31P => crate::v3_1p::api::create_context(in0, in1, &out, extent, fmt),
    };
    match res {
        Ok(id) => id,
        Err(e) => {
            set_last_error(&format_error(&e));
            0
        }
    }
}

#[cfg(target_os = "android")]
fn create_context_from_ahb_impl(
    variant: Variant,
    in0: *mut c_void,
    in1: *mut c_void,
    out_n: *const *mut c_void,
    out_count: usize,
    width: u32,
    height: u32,
    format: i32,
) -> i32 {
    let out = if out_count == 0 || out_n.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(out_n, out_count) }
            .iter()
            .map(|p| *p as *mut vk::AHardwareBuffer)
            .collect()
    };
    let extent = vk::Extent2D { width, height };
    let fmt = vk::Format::from_raw(format);
    let res = match variant {
        Variant::V31 => crate::v3_1::api::create_context_from_ahb(
            in0 as *mut vk::AHardwareBuffer,
            in1 as *mut vk::AHardwareBuffer,
            &out,
            extent,
            fmt,
        ),
        Variant::V31P => crate::v3_1p::api::create_context_from_ahb(
            in0 as *mut vk::AHardwareBuffer,
            in1 as *mut vk::AHardwareBuffer,
            &out,
            extent,
            fmt,
        ),
    };
    match res {
        Ok(id) => id,
        Err(e) => {
            set_last_error(&format_error(&e));
            0
        }
    }
}

fn present_context_impl(
    variant: Variant,
    id: i32,
    in_sem: i32,
    out_sem: *const i32,
    out_sem_count: usize,
) -> i32 {
    let outs = if out_sem_count == 0 || out_sem.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(out_sem, out_sem_count) }.to_vec()
    };
    let res = match variant {
        Variant::V31 => crate::v3_1::api::present_context(id, in_sem, &outs),
        Variant::V31P => crate::v3_1p::api::present_context(id, in_sem, &outs),
    };
    status(res)
}

fn delete_context_impl(variant: Variant, id: i32) -> i32 {
    let res = match variant {
        Variant::V31 => crate::v3_1::api::delete_context(id),
        Variant::V31P => crate::v3_1p::api::delete_context(id),
    };
    status(res)
}

fn finalize_impl(variant: Variant) {
    match variant {
        Variant::V31 => crate::v3_1::api::finalize(),
        Variant::V31P => crate::v3_1p::api::finalize(),
    }
}

#[cfg(target_os = "android")]
fn wait_idle_impl(variant: Variant) {
    match variant {
        Variant::V31 => crate::v3_1::api::wait_idle(),
        Variant::V31P => crate::v3_1p::api::wait_idle(),
    }
}

// ---------------------------------------------------------------------------
// Exported C symbols
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn lsfg_get_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_set_pipeline_cache_path(path: *const c_char) {
    if let Some(s) = cstr_ptr(path) {
        set_pipeline_cache_path(&s);
    } else {
        set_pipeline_cache_path("");
    }
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_3_1_initialize(
    device_uuid: u64,
    is_hdr: i32,
    flow_scale: f32,
    generation_count: u64,
    loader: Option<ShaderLoaderCb>,
    user_data: *mut c_void,
) -> i32 {
    initialize_impl(
        Variant::V31,
        device_uuid,
        is_hdr != 0,
        flow_scale,
        generation_count,
        loader,
        user_data,
    )
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_3_1_create_context(
    in0: i32,
    in1: i32,
    out_n: *const i32,
    out_count: usize,
    width: u32,
    height: u32,
    format: i32,
) -> i32 {
    create_context_impl(Variant::V31, in0, in1, out_n, out_count, width, height, format)
}

#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "C" fn lsfg_3_1_create_context_from_ahb(
    in0: *mut c_void,
    in1: *mut c_void,
    out_n: *const *mut c_void,
    out_count: usize,
    width: u32,
    height: u32,
    format: i32,
) -> i32 {
    create_context_from_ahb_impl(
        Variant::V31,
        in0,
        in1,
        out_n,
        out_count,
        width,
        height,
        format,
    )
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_3_1_present_context(
    id: i32,
    in_sem: i32,
    out_sem: *const i32,
    out_sem_count: usize,
) -> i32 {
    present_context_impl(Variant::V31, id, in_sem, out_sem, out_sem_count)
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_3_1_delete_context(id: i32) -> i32 {
    delete_context_impl(Variant::V31, id)
}

#[no_mangle]
pub extern "C" fn lsfg_3_1_finalize() {
    finalize_impl(Variant::V31);
}

#[cfg(target_os = "android")]
#[no_mangle]
pub extern "C" fn lsfg_3_1_wait_idle() {
    wait_idle_impl(Variant::V31);
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_3_1p_initialize(
    device_uuid: u64,
    is_hdr: i32,
    flow_scale: f32,
    generation_count: u64,
    loader: Option<ShaderLoaderCb>,
    user_data: *mut c_void,
) -> i32 {
    initialize_impl(
        Variant::V31P,
        device_uuid,
        is_hdr != 0,
        flow_scale,
        generation_count,
        loader,
        user_data,
    )
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_3_1p_create_context(
    in0: i32,
    in1: i32,
    out_n: *const i32,
    out_count: usize,
    width: u32,
    height: u32,
    format: i32,
) -> i32 {
    create_context_impl(Variant::V31P, in0, in1, out_n, out_count, width, height, format)
}

#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "C" fn lsfg_3_1p_create_context_from_ahb(
    in0: *mut c_void,
    in1: *mut c_void,
    out_n: *const *mut c_void,
    out_count: usize,
    width: u32,
    height: u32,
    format: i32,
) -> i32 {
    create_context_from_ahb_impl(
        Variant::V31P,
        in0,
        in1,
        out_n,
        out_count,
        width,
        height,
        format,
    )
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_3_1p_present_context(
    id: i32,
    in_sem: i32,
    out_sem: *const i32,
    out_sem_count: usize,
) -> i32 {
    present_context_impl(Variant::V31P, id, in_sem, out_sem, out_sem_count)
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_3_1p_delete_context(id: i32) -> i32 {
    delete_context_impl(Variant::V31P, id)
}

#[no_mangle]
pub extern "C" fn lsfg_3_1p_finalize() {
    finalize_impl(Variant::V31P);
}

#[cfg(target_os = "android")]
#[no_mangle]
pub extern "C" fn lsfg_3_1p_wait_idle() {
    wait_idle_impl(Variant::V31P);
}
