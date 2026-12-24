//! Rust port of LSFG-Android-Application/app/src/main/cpp/lsfg_render_loop.cpp.
//!
//! Worker thread, ping-pong AHB input slots, framegen (LSFG 4.0),
//! WSI swapchain output with CPU-blit fallback, post-processing stages,
//! pacing/vsync sleep, Shizuku timing and profiling counters. External crates
//! are called through their C ABI headers so there is no duplicate staticlib
//! symbol linkage.

#![allow(static_mut_refs)]

use std::cell::RefCell;
use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

use ash::vk;
use ash::vk::Handle;

use crate::vk_session::{VkSession, K_COMMAND_RING_SIZE};

pub const K_RENDER_LOOP_ALREADY_INIT: i32 = -40;
pub const K_RENDER_LOOP_SESSION_FAILED: i32 = -41;
pub const K_RENDER_LOOP_FRAMEGEN_FAILED: i32 = -42;
pub const K_RENDER_LOOP_BUFFER_ALLOC: i32 = -43;
pub const K_RENDER_LOOP_FRAMEGEN_DISABLED: i32 = 1;
pub const K_OK: i32 = 0;

const ANDROID_LOG_INFO: c_int = 4;
const ANDROID_LOG_WARN: c_int = 5;
const ANDROID_LOG_ERROR: c_int = 6;

const K_POST_RING_SIZE: usize = 128;
const K_ENABLE_WSI_SWAPCHAIN: bool = true;

const AHB_USAGE_CPU_READ_RARELY: u64 = 2;
const WINDOW_FORMAT_RGBA_8888: i32 = 1;

// ---------------------------------------------------------------------------
// C ABI types
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LsfgRenderLoopConfig {
    pub width: u32,
    pub height: u32,
    pub multiplier: i32,
    pub flow_scale: f32,
    pub performance: u8,
    pub hdr: u8,
    pub anti_artifacts: u8,
    pub framegen_fp16: u8,
    pub npu_post_processing: u8,
    pub npu_preset: i32,
    pub npu_upscale_factor: i32,
    pub npu_amount: f32,
    pub npu_radius: f32,
    pub npu_threshold: f32,
    pub npu_fp16: u8,
    pub cpu_post_processing: u8,
    pub cpu_preset: i32,
    pub cpu_strength: f32,
    pub cpu_saturation: f32,
    pub cpu_vibrance: f32,
    pub cpu_vignette: f32,
    pub gpu_post_processing: u8,
    pub gpu_stage: i32,
    pub gpu_method: i32,
    pub gpu_upscale_factor: f32,
    pub gpu_sharpness: f32,
    pub gpu_strength: f32,
    pub target_fps_cap: i32,
    pub ema_alpha: f32,
    pub outlier_ratio: f32,
    pub vsync_slack_ms: f32,
    pub queue_depth: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LsfgAhbImage {
    ahb: *mut c_void,
    owns_ahb: u32,
    image: u64,
    memory: u64,
    extent_width: u32,
    extent_height: u32,
    format: i32,
    exported_fd: i32,
}

impl LsfgAhbImage {
    const fn empty() -> Self {
        Self {
            ahb: std::ptr::null_mut(),
            owns_ahb: 0,
            image: 0,
            memory: 0,
            extent_width: 0,
            extent_height: 0,
            format: vk::Format::UNDEFINED.as_raw(),
            exported_fd: -1,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AhbDesc {
    width: u32,
    height: u32,
    layers: u32,
    format: u32,
    usage: u64,
    stride: u32,
    rfu0: u32,
    rfu1: u64,
}

#[repr(C)]
struct ANativeWindowBuffer {
    width: i32,
    height: i32,
    stride: i32,
    format: i32,
    bits: *mut c_void,
    reserved: [u32; 6],
}

impl Default for ANativeWindowBuffer {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            stride: 0,
            format: 0,
            bits: std::ptr::null_mut(),
            reserved: [0; 6],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LsfgAppliedPacing {
    target_fps_cap: i32,
    ema_alpha_micro: i64,
    outlier_ratio_micro: i64,
    vsync_slack_ns: i64,
    queue_depth: i32,
}

#[repr(C)]
struct LsfgGpuPostConfig {
    method: i32,
    sharpness: f32,
    strength: f32,
}

#[repr(C)]
struct LsfgGpuPostImage {
    image: u64,
    width: u32,
    height: u32,
    format: i32,
}

#[repr(C)]
struct LsfgNnapiPostConfig {
    preset: i32,
    upscale_factor: i32,
    amount: f32,
    radius: f32,
    threshold: f32,
    fp16: i32,
}

#[repr(C)]
struct LsfgCpuPostConfig {
    preset: i32,
    strength: f32,
    saturation: f32,
    vibrance: f32,
    vignette: f32,
}

type ShaderLoaderCb =
    unsafe extern "C" fn(*const c_char, *mut usize, *mut c_void) -> *const u8;

// ---------------------------------------------------------------------------
// External C ABI wrappers (Android uses the real linked crates; host builds
// provide inert stubs so cargo test can exercise pure logic).
// ---------------------------------------------------------------------------

#[cfg(target_os = "android")]
#[allow(dead_code)]
mod ext {
    use super::*;

    extern "C" {
        pub fn lsfg_ring_log(tag: *const c_char, level: c_int, msg: *const c_char);

        pub fn lsfg_ahb_create_image(
            instance: u64,
            physical_device: u64,
            device: u64,
            w: u32,
            h: u32,
            format: i32,
            out: *mut LsfgAhbImage,
        ) -> i32;
        pub fn lsfg_ahb_import_image(
            instance: u64,
            physical_device: u64,
            device: u64,
            ahb: *mut c_void,
            out: *mut LsfgAhbImage,
        ) -> i32;
        pub fn lsfg_ahb_destroy_image(instance: u64, device: u64, img: *mut LsfgAhbImage);
        pub fn lsfg_vk_init_in_slot_image_layout(
            instance: u64,
            device: u64,
            queue: u64,
            family_idx: u32,
            command_pool: u64,
            image: u64,
        );
        #[allow(clippy::too_many_arguments)]
        pub fn lsfg_vk_copy_image(
            instance: u64,
            device: u64,
            queue: u64,
            family_idx: u32,
            command_pool: u64,
            src_image: u64,
            src_w: u32,
            src_h: u32,
            dst_image: u64,
            dst_w: u32,
            dst_h: u32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn lsfg_vk_copy_image_async(
            instance: u64,
            device: u64,
            queue: u64,
            family_idx: u32,
            command_pool: u64,
            src_image: u64,
            src_w: u32,
            src_h: u32,
            dst_image: u64,
            dst_w: u32,
            dst_h: u32,
            out_sem_fd: *mut i32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn lsfg_vk_blit_image(
            instance: u64,
            device: u64,
            queue: u64,
            family_idx: u32,
            command_pool: u64,
            src_image: u64,
            src_w: u32,
            src_h: u32,
            dst_image: u64,
            dst_w: u32,
            dst_h: u32,
        ) -> i32;

        pub fn lsfg_render_apply_pacing(
            target_fps_cap: i32,
            ema_alpha: f32,
            outlier_ratio: f32,
            vsync_slack_ms: f32,
            queue_depth: i32,
        ) -> LsfgAppliedPacing;
        pub fn lsfg_render_capture_content_hash(ahb: *mut c_void) -> u32;
        pub fn lsfg_render_should_suppress(
            prev_ahb: *mut c_void,
            prev_w: u32,
            prev_h: u32,
            cur_ahb: *mut c_void,
            cur_w: u32,
            cur_h: u32,
        ) -> i32;
        pub fn lsfg_render_sleep_until_vsync(
            now_ns: i64,
            deadline_ns: i64,
            last_posted_ns: i64,
            slot_budget_ns: i64,
            period_ns: i64,
            slack_ns: i64,
        ) -> i64;
        pub fn lsfg_render_gpu_method_name(method: i32) -> *const c_char;
        pub fn lsfg_render_gpu_stage_name(stage: i32) -> *const c_char;

        pub fn lsfg_gpu_post_create() -> *mut c_void;
        pub fn lsfg_gpu_post_destroy(self_: *mut c_void);
        pub fn lsfg_gpu_post_reset(self_: *mut c_void, instance: u64, device: u64);
        #[allow(clippy::too_many_arguments)]
        pub fn lsfg_gpu_post_process(
            self_: *mut c_void,
            instance: u64,
            device: u64,
            compute_queue: u64,
            compute_family_idx: u32,
            command_pool: u64,
            src: *const LsfgGpuPostImage,
            dst: *const LsfgGpuPostImage,
            config: *const LsfgGpuPostConfig,
        ) -> i32;

        pub fn lsfg_nnapi_post_create() -> *mut c_void;
        pub fn lsfg_nnapi_post_destroy(self_: *mut c_void);
        pub fn lsfg_nnapi_post_configure(
            self_: *mut c_void,
            width: u32,
            height: u32,
            config: *const LsfgNnapiPostConfig,
        ) -> i32;
        pub fn lsfg_nnapi_post_process_rgba8888(
            self_: *mut c_void,
            src: *const u8,
            src_stride_bytes: u32,
            dst: *mut u8,
            dst_stride_bytes: u32,
        ) -> i32;
        pub fn lsfg_nnapi_post_reset(self_: *mut c_void);
        pub fn lsfg_nnapi_post_output_width(self_: *const c_void) -> u32;
        pub fn lsfg_nnapi_post_output_height(self_: *const c_void) -> u32;

        pub fn lsfg_nnapi_accelerator_devices(out: *mut *mut c_void, cap: u32) -> u32;
        pub fn lsfg_nnapi_summary(out: *mut c_char, cap: u32) -> u32;

        pub fn lsfg_cpu_post_create() -> *mut c_void;
        pub fn lsfg_cpu_post_destroy(self_: *mut c_void);
        pub fn lsfg_cpu_post_reset(self_: *mut c_void);
        pub fn lsfg_cpu_post_configure(
            self_: *mut c_void,
            width: u32,
            height: u32,
            config: *const LsfgCpuPostConfig,
        ) -> i32;
        pub fn lsfg_cpu_post_process(
            self_: *mut c_void,
            src: *const u8,
            src_stride: u32,
            dst: *mut u8,
            dst_stride: u32,
            w: u32,
            h: u32,
        ) -> i32;

        pub fn lsfg_shader_fp16_available(cache_dir: *const c_char) -> bool;
        pub fn lsfg_shader_half_variant_exists(name: *const c_char) -> bool;
        pub fn lsfg_shader_load_spirv_by_name(
            cache_dir: *const c_char,
            name: *const c_char,
            out_len: *mut usize,
        ) -> *mut u8;
        pub fn lsfg_shader_free(ptr: *mut u8, len: usize);

        pub fn lsfg_set_pipeline_cache_path(path: *const c_char);
        pub fn lsfg_get_last_error() -> *const c_char;
        pub fn lsfg_4_0_initialize(
            device_uuid: u64,
            is_hdr: i32,
            flow_scale: f32,
            generation_count: u64,
            loader: Option<ShaderLoaderCb>,
            user_data: *mut c_void,
        ) -> i32;
        pub fn lsfg_4_0_create_context(
            in0: i32,
            in1: i32,
            out_n: *const i32,
            out_count: usize,
            width: u32,
            height: u32,
            format: i32,
        ) -> i32;
        pub fn lsfg_4_0_create_context_from_ahb(
            in0: *mut c_void,
            in1: *mut c_void,
            out_n: *const *mut c_void,
            out_count: usize,
            width: u32,
            height: u32,
            format: i32,
        ) -> i32;
        pub fn lsfg_4_0_present_context(
            id: i32,
            in_sem: i32,
            out_sem: *const i32,
            out_sem_count: usize,
            swap_inputs: i32,
        ) -> i32;
        pub fn lsfg_4_0_delete_context(id: i32) -> i32;
        pub fn lsfg_4_0_finalize();
        pub fn lsfg_4_0_wait_idle();

        pub fn ANativeWindow_acquire(window: *mut c_void);
        pub fn ANativeWindow_release(window: *mut c_void);
        pub fn ANativeWindow_setBuffersGeometry(
            window: *mut c_void,
            width: i32,
            height: i32,
            format: i32,
        ) -> i32;
        pub fn ANativeWindow_lock(
            window: *mut c_void,
            out_buffer: *mut ANativeWindowBuffer,
            in_out_dirty_bounds: *mut c_void,
        ) -> i32;
        pub fn ANativeWindow_unlockAndPost(window: *mut c_void) -> i32;

        pub fn AHardwareBuffer_acquire(buffer: *mut c_void);
        pub fn AHardwareBuffer_release(buffer: *mut c_void);
        pub fn AHardwareBuffer_describe(buffer: *const c_void, out_desc: *mut AhbDesc);
        pub fn AHardwareBuffer_lock(
            buffer: *mut c_void,
            usage: u64,
            fence: i32,
            rect: *const c_void,
            out_vaddr: *mut *mut c_void,
        ) -> i32;
        pub fn AHardwareBuffer_unlock(buffer: *mut c_void, fence: *mut i32) -> i32;
    }
}

#[cfg(not(target_os = "android"))]
#[allow(non_snake_case)]
mod ext {
    use super::*;

    pub unsafe fn lsfg_ring_log(_tag: *const c_char, _level: c_int, _msg: *const c_char) {}

    pub unsafe fn lsfg_ahb_create_image(
        _instance: u64,
        _physical_device: u64,
        _device: u64,
        _w: u32,
        _h: u32,
        _format: i32,
        out: *mut LsfgAhbImage,
    ) -> i32 {
        if !out.is_null() {
            *out = LsfgAhbImage::empty();
        }
        -1
    }
    pub unsafe fn lsfg_ahb_import_image(
        _instance: u64,
        _physical_device: u64,
        _device: u64,
        _ahb: *mut c_void,
        out: *mut LsfgAhbImage,
    ) -> i32 {
        if !out.is_null() {
            *out = LsfgAhbImage::empty();
        }
        -1
    }
    pub unsafe fn lsfg_ahb_destroy_image(
        _instance: u64,
        _device: u64,
        _img: *mut LsfgAhbImage,
    ) {
    }
    pub unsafe fn lsfg_vk_init_in_slot_image_layout(
        _instance: u64,
        _device: u64,
        _queue: u64,
        _family_idx: u32,
        _command_pool: u64,
        _image: u64,
    ) {
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lsfg_vk_copy_image(
        _instance: u64,
        _device: u64,
        _queue: u64,
        _family_idx: u32,
        _command_pool: u64,
        _src_image: u64,
        _src_w: u32,
        _src_h: u32,
        _dst_image: u64,
        _dst_w: u32,
        _dst_h: u32,
    ) -> i32 {
        0
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lsfg_vk_copy_image_async(
        _instance: u64,
        _device: u64,
        _queue: u64,
        _family_idx: u32,
        _command_pool: u64,
        _src_image: u64,
        _src_w: u32,
        _src_h: u32,
        _dst_image: u64,
        _dst_w: u32,
        _dst_h: u32,
        out_sem_fd: *mut i32,
    ) -> i32 {
        if !out_sem_fd.is_null() {
            *out_sem_fd = -1;
        }
        0
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lsfg_vk_blit_image(
        _instance: u64,
        _device: u64,
        _queue: u64,
        _family_idx: u32,
        _command_pool: u64,
        _src_image: u64,
        _src_w: u32,
        _src_h: u32,
        _dst_image: u64,
        _dst_w: u32,
        _dst_h: u32,
    ) -> i32 {
        0
    }

    pub unsafe fn lsfg_render_apply_pacing(
        target_fps_cap: i32,
        ema_alpha: f32,
        outlier_ratio: f32,
        vsync_slack_ms: f32,
        queue_depth: i32,
    ) -> LsfgAppliedPacing {
        LsfgAppliedPacing {
            target_fps_cap,
            ema_alpha_micro: (ema_alpha as f64 * 1_000_000.0) as i64,
            outlier_ratio_micro: (outlier_ratio as f64 * 1_000_000.0) as i64,
            vsync_slack_ns: (vsync_slack_ms as f64 * 1_000_000.0) as i64,
            queue_depth,
        }
    }
    pub unsafe fn lsfg_render_capture_content_hash(_ahb: *mut c_void) -> u32 {
        0
    }
    pub unsafe fn lsfg_render_should_suppress(
        _prev_ahb: *mut c_void,
        _prev_w: u32,
        _prev_h: u32,
        _cur_ahb: *mut c_void,
        _cur_w: u32,
        _cur_h: u32,
    ) -> i32 {
        0
    }
    pub unsafe fn lsfg_render_sleep_until_vsync(
        _now_ns: i64,
        deadline_ns: i64,
        _last_posted_ns: i64,
        _slot_budget_ns: i64,
        _period_ns: i64,
        _slack_ns: i64,
    ) -> i64 {
        deadline_ns
    }
    pub unsafe fn lsfg_render_gpu_method_name(_method: i32) -> *const c_char {
        b"FSR1_EASU_RCAS\0".as_ptr() as *const c_char
    }
    pub unsafe fn lsfg_render_gpu_stage_name(stage: i32) -> *const c_char {
        if stage == 0 {
            b"before_lsfg\0".as_ptr() as *const c_char
        } else {
            b"after_lsfg\0".as_ptr() as *const c_char
        }
    }

    pub unsafe fn lsfg_gpu_post_create() -> *mut c_void {
        std::ptr::null_mut()
    }
    pub unsafe fn lsfg_gpu_post_destroy(_self_: *mut c_void) {}
    pub unsafe fn lsfg_gpu_post_reset(_self_: *mut c_void, _instance: u64, _device: u64) {}
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lsfg_gpu_post_process(
        _self_: *mut c_void,
        _instance: u64,
        _device: u64,
        _compute_queue: u64,
        _compute_family_idx: u32,
        _command_pool: u64,
        _src: *const LsfgGpuPostImage,
        _dst: *const LsfgGpuPostImage,
        _config: *const LsfgGpuPostConfig,
    ) -> i32 {
        0
    }

    pub unsafe fn lsfg_nnapi_post_create() -> *mut c_void {
        std::ptr::null_mut()
    }
    pub unsafe fn lsfg_nnapi_post_destroy(_self_: *mut c_void) {}
    pub unsafe fn lsfg_nnapi_post_configure(
        _self_: *mut c_void,
        _width: u32,
        _height: u32,
        _config: *const LsfgNnapiPostConfig,
    ) -> i32 {
        0
    }
    pub unsafe fn lsfg_nnapi_post_process_rgba8888(
        _self_: *mut c_void,
        _src: *const u8,
        _src_stride_bytes: u32,
        _dst: *mut u8,
        _dst_stride_bytes: u32,
    ) -> i32 {
        0
    }
    pub unsafe fn lsfg_nnapi_post_reset(_self_: *mut c_void) {}
    pub unsafe fn lsfg_nnapi_post_output_width(_self_: *const c_void) -> u32 {
        0
    }
    pub unsafe fn lsfg_nnapi_post_output_height(_self_: *const c_void) -> u32 {
        0
    }
    pub unsafe fn lsfg_nnapi_accelerator_devices(_out: *mut *mut c_void, _cap: u32) -> u32 {
        0
    }
    pub unsafe fn lsfg_nnapi_summary(_out: *mut c_char, _cap: u32) -> u32 {
        0
    }

    pub unsafe fn lsfg_cpu_post_create() -> *mut c_void {
        std::ptr::null_mut()
    }
    pub unsafe fn lsfg_cpu_post_destroy(_self_: *mut c_void) {}
    pub unsafe fn lsfg_cpu_post_reset(_self_: *mut c_void) {}
    pub unsafe fn lsfg_cpu_post_configure(
        _self_: *mut c_void,
        _width: u32,
        _height: u32,
        _config: *const LsfgCpuPostConfig,
    ) -> i32 {
        0
    }
    pub unsafe fn lsfg_cpu_post_process(
        _self_: *mut c_void,
        _src: *const u8,
        _src_stride: u32,
        _dst: *mut u8,
        _dst_stride: u32,
        _w: u32,
        _h: u32,
    ) -> i32 {
        0
    }

    pub unsafe fn lsfg_shader_fp16_available(_cache_dir: *const c_char) -> bool {
        false
    }
    pub unsafe fn lsfg_shader_half_variant_exists(_name: *const c_char) -> bool {
        false
    }
    pub unsafe fn lsfg_shader_load_spirv_by_name(
        _cache_dir: *const c_char,
        _name: *const c_char,
        out_len: *mut usize,
    ) -> *mut u8 {
        if !out_len.is_null() {
            *out_len = 0;
        }
        std::ptr::null_mut()
    }
    pub unsafe fn lsfg_shader_free(_ptr: *mut u8, _len: usize) {}

    pub unsafe fn lsfg_set_pipeline_cache_path(_path: *const c_char) {}
    pub unsafe fn lsfg_get_last_error() -> *const c_char {
        b"stub error\0".as_ptr() as *const c_char
    }
    pub unsafe fn lsfg_4_0_initialize(
        _device_uuid: u64,
        _is_hdr: i32,
        _flow_scale: f32,
        _generation_count: u64,
        _loader: Option<ShaderLoaderCb>,
        _user_data: *mut c_void,
    ) -> i32 {
        -1
    }
    #[allow(dead_code)]
    pub unsafe fn lsfg_4_0_create_context(
        _in0: i32,
        _in1: i32,
        _out_n: *const i32,
        _out_count: usize,
        _width: u32,
        _height: u32,
        _format: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lsfg_4_0_create_context_from_ahb(
        _in0: *mut c_void,
        _in1: *mut c_void,
        _out_n: *const *mut c_void,
        _out_count: usize,
        _width: u32,
        _height: u32,
        _format: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lsfg_4_0_present_context(
        _id: i32,
        _in_sem: i32,
        _out_sem: *const i32,
        _out_sem_count: usize,
        _swap_inputs: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lsfg_4_0_delete_context(_id: i32) -> i32 {
        -1
    }
    pub unsafe fn lsfg_4_0_finalize() {}
    pub unsafe fn lsfg_4_0_wait_idle() {}

    pub unsafe fn ANativeWindow_acquire(_window: *mut c_void) {}
    pub unsafe fn ANativeWindow_release(_window: *mut c_void) {}
    pub unsafe fn ANativeWindow_setBuffersGeometry(
        _window: *mut c_void,
        _width: i32,
        _height: i32,
        _format: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn ANativeWindow_lock(
        _window: *mut c_void,
        _out_buffer: *mut ANativeWindowBuffer,
        _in_out_dirty_bounds: *mut c_void,
    ) -> i32 {
        -1
    }
    pub unsafe fn ANativeWindow_unlockAndPost(_window: *mut c_void) -> i32 {
        -1
    }

    pub unsafe fn AHardwareBuffer_acquire(_buffer: *mut c_void) {}
    pub unsafe fn AHardwareBuffer_release(_buffer: *mut c_void) {}
    pub unsafe fn AHardwareBuffer_describe(_buffer: *const c_void, _out_desc: *mut AhbDesc) {}
    pub unsafe fn AHardwareBuffer_lock(
        _buffer: *mut c_void,
        _usage: u64,
        _fence: i32,
        _rect: *const c_void,
        _out_vaddr: *mut *mut c_void,
    ) -> i32 {
        -1
    }
    pub unsafe fn AHardwareBuffer_unlock(_buffer: *mut c_void, _fence: *mut i32) -> i32 {
        0
    }
}

// ---------------------------------------------------------------------------
// Logging helpers
// ---------------------------------------------------------------------------

fn log_msg(level: c_int, msg: &str) {
    let tag = b"lsfg-vk-loop\0";
    let clean = msg.replace('\0', "");
    if let Ok(c) = CString::new(clean) {
        unsafe {
            ext::lsfg_ring_log(tag.as_ptr() as *const c_char, level, c.as_ptr());
        }
    }
}

macro_rules! log_e {
    ($($arg:tt)*) => { log_msg(ANDROID_LOG_ERROR, &format!($($arg)*)) };
}
macro_rules! log_w {
    ($($arg:tt)*) => { log_msg(ANDROID_LOG_WARN, &format!($($arg)*)) };
}
macro_rules! log_i {
    ($($arg:tt)*) => { log_msg(ANDROID_LOG_INFO, &format!($($arg)*)) };
}

fn now_ns() -> i64 {
    let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
    unsafe {
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
    }
    ts.tv_sec as i64 * 1_000_000_000 + ts.tv_nsec as i64
}

// ---------------------------------------------------------------------------
// Global state
// ---------------------------------------------------------------------------

struct Atomics {
    bypass: AtomicBool,
    framegen_auto_disabled: AtomicBool,
    output_stalled: AtomicBool,
    anti_artifacts: AtomicBool,
    npu_post_processing: AtomicBool,
    cpu_post_processing: AtomicBool,
    generated_frames: AtomicU64,
    posted_frames: AtomicU64,
    unique_captures: AtomicU64,
    raw_captures: AtomicU64,
    post_ring_timestamps: [AtomicU64; K_POST_RING_SIZE],
    post_ring_head: AtomicU64,
    push_log_count: AtomicU32,
    blit_log_count: AtomicU32,
    profile_snapshot_copy_ns: AtomicI64,
    profile_snapshot_present_ns: AtomicI64,
    profile_snapshot_wait_idle_ns: AtomicI64,
    profile_snapshot_blit_ns: AtomicI64,
    profile_snapshot_total_ns: AtomicI64,
    profile_snapshot_queue_ns: AtomicI64,
    profile_snapshot_latency_ns: AtomicI64,
    profile_snapshot_blit_count: AtomicI64,
    profile_snapshot_samples: AtomicI64,
    shizuku_timing_enabled: AtomicBool,
    shizuku_sample_timestamp_ns: AtomicI64,
    shizuku_frame_time_ns: AtomicI64,
    shizuku_pacing_jitter_ns: AtomicI64,
    vsync_period_ns: AtomicI64,
    target_fps_cap_hz: AtomicI32,
    ema_alpha_micro: AtomicI64,
    outlier_ratio_micro: AtomicI64,
    vsync_slack_ns: AtomicI64,
    queue_depth: AtomicI32,
}

impl Atomics {
    const fn new() -> Self {
        Self {
            bypass: AtomicBool::new(false),
            framegen_auto_disabled: AtomicBool::new(false),
            output_stalled: AtomicBool::new(false),
            anti_artifacts: AtomicBool::new(false),
            npu_post_processing: AtomicBool::new(false),
            cpu_post_processing: AtomicBool::new(false),
            generated_frames: AtomicU64::new(0),
            posted_frames: AtomicU64::new(0),
            unique_captures: AtomicU64::new(0),
            raw_captures: AtomicU64::new(0),
            post_ring_timestamps: [const { AtomicU64::new(0) }; K_POST_RING_SIZE],
            post_ring_head: AtomicU64::new(0),
            push_log_count: AtomicU32::new(0),
            blit_log_count: AtomicU32::new(0),
            profile_snapshot_copy_ns: AtomicI64::new(0),
            profile_snapshot_present_ns: AtomicI64::new(0),
            profile_snapshot_wait_idle_ns: AtomicI64::new(0),
            profile_snapshot_blit_ns: AtomicI64::new(0),
            profile_snapshot_total_ns: AtomicI64::new(0),
            profile_snapshot_queue_ns: AtomicI64::new(0),
            profile_snapshot_latency_ns: AtomicI64::new(0),
            profile_snapshot_blit_count: AtomicI64::new(0),
            profile_snapshot_samples: AtomicI64::new(0),
            shizuku_timing_enabled: AtomicBool::new(false),
            shizuku_sample_timestamp_ns: AtomicI64::new(0),
            shizuku_frame_time_ns: AtomicI64::new(0),
            shizuku_pacing_jitter_ns: AtomicI64::new(0),
            vsync_period_ns: AtomicI64::new(0),
            target_fps_cap_hz: AtomicI32::new(0),
            ema_alpha_micro: AtomicI64::new(125000),
            outlier_ratio_micro: AtomicI64::new(4_000_000),
            vsync_slack_ns: AtomicI64::new(2_000_000),
            queue_depth: AtomicI32::new(4),
        }
    }
}

static ATOMS: Atomics = Atomics::new();

struct CaptureHash {
    last_hash: u32,
    valid: bool,
}

static CAPTURE_HASH: Mutex<CaptureHash> = Mutex::new(CaptureHash {
    last_hash: 0,
    valid: false,
});

struct SwapchainState {
    acquire_timeout_streak: u32,
    stall_episode: bool,
    stall_episode_start_ns: i64,
    success_streak: u32,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    extent: vk::Extent2D,
    format: vk::Format,
    images: Vec<vk::Image>,
    acquire_sems: Vec<vk::Semaphore>,
    render_sems: Vec<vk::Semaphore>,
    acquire_cursor: u32,
    out_of_date: bool,
    disabled_for_session: bool,
}

impl SwapchainState {
    const fn new() -> Self {
        Self {
            acquire_timeout_streak: 0,
            stall_episode: false,
            stall_episode_start_ns: 0,
            success_streak: 0,
            surface: vk::SurfaceKHR::null(),
            swapchain: vk::SwapchainKHR::null(),
            extent: vk::Extent2D {
                width: 0,
                height: 0,
            },
            format: vk::Format::UNDEFINED,
            images: Vec::new(),
            acquire_sems: Vec::new(),
            render_sems: Vec::new(),
            acquire_cursor: 0,
            out_of_date: false,
            disabled_for_session: false,
        }
    }
}

#[derive(Clone, Copy)]
struct PendingFrame {
    ahb: usize,
    queued_at_ns: i64,
    capture_timestamp_ns: i64,
}

struct SharedInner {
    initialized: bool,
    out_window: usize,
    out_width: u32,
    out_height: u32,
    swap_win_w: u32,
    swap_win_h: u32,
    window_cpu_producer_locked: bool,
    win_geom_w: u32,
    win_geom_h: u32,
    win_geom_fmt: i32,
    luma_gate_open: bool,
    luma_gate_dark_count: u32,
    luma_gate_start_ns: i64,
    pending: VecDeque<PendingFrame>,
    stop_requested: bool,
    vk: Option<VkSession>,
    swap: SwapchainState,
    worker: Option<JoinHandle<()>>,
}

unsafe impl Send for SharedInner {}

impl SharedInner {
    const fn new() -> Self {
        Self {
            initialized: false,
            out_window: 0,
            out_width: 0,
            out_height: 0,
            swap_win_w: 0,
            swap_win_h: 0,
            window_cpu_producer_locked: false,
            win_geom_w: 0,
            win_geom_h: 0,
            win_geom_fmt: 0,
            luma_gate_open: false,
            luma_gate_dark_count: 0,
            luma_gate_start_ns: 0,
            pending: VecDeque::new(),
            stop_requested: false,
            vk: None,
            swap: SwapchainState::new(),
            worker: None,
        }
    }
}

struct LoaderCtx {
    cache: String,
    cache_c: CString,
    use_half: bool,
}

struct WorkerData {
    performance_mode: bool,
    framegen_init_ok: bool,
    framegen_fp16: bool,
    hdr: bool,
    flow_scale: f32,
    framegen_ctx_id: i32,
    multiplier: i32,

    vk_instance: u64,
    vk_physical: u64,
    vk_device: u64,
    vk_queue: u64,
    vk_family: u32,
    vk_pool: u64,
    device_uuid: u64,

    in_slot: [LsfgAhbImage; 2],
    frames_copied: u64,
    presents_done: u64,

    npu_preset: i32,
    npu_upscale_factor: i32,
    npu_amount: f32,
    npu_radius: f32,
    npu_threshold: f32,
    npu_fp16: bool,
    npu_post: usize,

    cpu_preset: i32,
    cpu_strength: f32,
    cpu_saturation: f32,
    cpu_vibrance: f32,
    cpu_vignette: f32,
    cpu_post: usize,

    gpu_post_processing: bool,
    gpu_stage: i32,
    gpu_method: i32,
    gpu_upscale_factor: f32,
    gpu_sharpness: f32,
    gpu_strength: f32,
    gpu_noop_logged: bool,
    gpu_post_image: LsfgAhbImage,
    gpu_post: usize,

    outputs: Vec<LsfgAhbImage>,
    loader_ctx: usize,
}

unsafe impl Send for WorkerData {}

impl WorkerData {
    const fn new() -> Self {
        Self {
            performance_mode: false,
            framegen_init_ok: false,
            framegen_fp16: false,
            hdr: false,
            flow_scale: 1.0,
            framegen_ctx_id: -1,
            multiplier: 2,
            vk_instance: 0,
            vk_physical: 0,
            vk_device: 0,
            vk_queue: 0,
            vk_family: 0,
            vk_pool: 0,
            device_uuid: 0,
            in_slot: [LsfgAhbImage::empty(); 2],
            frames_copied: 0,
            presents_done: 0,
            npu_preset: 0,
            npu_upscale_factor: 1,
            npu_amount: 0.5,
            npu_radius: 1.0,
            npu_threshold: 0.0,
            npu_fp16: true,
            npu_post: 0,
            cpu_preset: 0,
            cpu_strength: 0.5,
            cpu_saturation: 0.5,
            cpu_vibrance: 0.0,
            cpu_vignette: 0.0,
            cpu_post: 0,
            gpu_post_processing: false,
            gpu_stage: 1,
            gpu_method: 0,
            gpu_upscale_factor: 1.0,
            gpu_sharpness: 0.5,
            gpu_strength: 0.5,
            gpu_noop_logged: false,
            gpu_post_image: LsfgAhbImage::empty(),
            gpu_post: 0,
            outputs: Vec::new(),
            loader_ctx: 0,
        }
    }
}

static SHARED: Mutex<SharedInner> = Mutex::new(SharedInner::new());
static WORKER: Mutex<WorkerData> = Mutex::new(WorkerData::new());
static PENDING_CV: Condvar = Condvar::new();
static LOGGED_BLIT_MODE: AtomicBool = AtomicBool::new(false);

fn shared() -> MutexGuard<'static, SharedInner> {
    match SHARED.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

fn worker() -> MutexGuard<'static, WorkerData> {
    match WORKER.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

fn capture_hash() -> MutexGuard<'static, CaptureHash> {
    match CAPTURE_HASH.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

// ---------------------------------------------------------------------------
// Pure helpers (host-testable)
// ---------------------------------------------------------------------------

fn clamp01(value: f32) -> f32 {
    if value < 0.0 {
        0.0
    } else if value > 1.0 {
        1.0
    } else {
        value
    }
}

fn clamp_scale(value: f32) -> f32 {
    if value < 1.0 {
        1.0
    } else if value > 2.0 {
        2.0
    } else {
        value
    }
}

fn total_multiplier(raw: i32) -> i32 {
    if raw > 1 {
        raw
    } else {
        2
    }
}

fn preset_in_range(raw: i32, max: i32) -> i32 {
    if raw < 0 || raw > max {
        0
    } else {
        raw
    }
}

struct CaptureCadence {
    ema_ns: f64,
    ema_init: bool,
    consecutive_outliers: i32,
    consecutive_dropped_gaps: i32,
}

impl CaptureCadence {
    fn new() -> Self {
        Self {
            ema_ns: 0.0,
            ema_init: false,
            consecutive_outliers: 0,
            consecutive_dropped_gaps: 0,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_capture_interval_ns(
    cadence: &mut CaptureCadence,
    have_shizuku_cadence: bool,
    have_capture_delta: bool,
    capture_ts_ns: i64,
    prev_capture_ts_ns: i64,
    shizuku_frame_time_ns: i64,
    outlier_ratio_micro: i64,
    ema_alpha_micro: i64,
    cap_hz: i32,
    frames_per_pair: i32,
) -> i64 {
    if have_shizuku_cadence || have_capture_delta {
        const MIN_NS: f64 = 8.0 * 1_000_000.0;
        const ABS_MAX_NS: f64 = 1000.0 * 1_000_000.0;

        let mut raw_ns = if have_capture_delta {
            (capture_ts_ns - prev_capture_ts_ns) as f64
        } else {
            shizuku_frame_time_ns as f64
        };
        if raw_ns < MIN_NS {
            raw_ns = MIN_NS;
        }

        if !cadence.ema_init {
            cadence.ema_ns = raw_ns;
            cadence.ema_init = true;
            cadence.consecutive_outliers = 0;
        } else {
            // A gap of ~N x the established cadence means N-1 captures were
            // dropped (queue full), not that the source slowed down. Feeding
            // that gap into the EMA stretches the pacing step, which causes
            // more drops — a positive feedback loop.
            let multiple = (raw_ns / cadence.ema_ns).round();
            let dropped_gap = multiple >= 1.5
                && multiple <= 4.0
                && (raw_ns / multiple - cadence.ema_ns).abs() <= 0.35 * cadence.ema_ns;
            if dropped_gap {
                cadence.consecutive_dropped_gaps += 1;
                if cadence.consecutive_dropped_gaps >= 6 {
                    // Sustained slower cadence: accept as genuine.
                    cadence.ema_ns = raw_ns;
                    cadence.consecutive_dropped_gaps = 0;
                } else {
                    let per_frame = (raw_ns / multiple).max(MIN_NS);
                    let alpha = ema_alpha_micro as f64 / 1_000_000.0;
                    cadence.ema_ns = alpha * per_frame + (1.0 - alpha) * cadence.ema_ns;
                    raw_ns = per_frame;
                }
                cadence.consecutive_outliers = 0;
            } else {
                cadence.consecutive_dropped_gaps = 0;
                let k_outlier = outlier_ratio_micro as f64 / 1_000_000.0;
                let outlier =
                    raw_ns > k_outlier * cadence.ema_ns || raw_ns * k_outlier < cadence.ema_ns;
                if outlier {
                    cadence.consecutive_outliers += 1;
                    if cadence.consecutive_outliers >= 3 {
                        cadence.ema_ns = raw_ns;
                        cadence.consecutive_outliers = 0;
                    }
                } else {
                    let alpha = ema_alpha_micro as f64 / 1_000_000.0;
                    cadence.ema_ns = alpha * raw_ns + (1.0 - alpha) * cadence.ema_ns;
                    cadence.consecutive_outliers = 0;
                }
            }
        }

        let mut dyn_max_ns = 2.0 * cadence.ema_ns;
        if dyn_max_ns > ABS_MAX_NS {
            dyn_max_ns = ABS_MAX_NS;
        }
        if raw_ns > dyn_max_ns {
            raw_ns = dyn_max_ns;
        }

        if cap_hz > 0 {
            let cap_floor_ns = frames_per_pair as f64 * 1_000_000_000.0 / cap_hz as f64;
            if raw_ns < cap_floor_ns {
                raw_ns = cap_floor_ns;
            }
        }
        raw_ns as i64
    } else if capture_ts_ns <= 0 {
        16_000_000
    } else {
        0
    }
}

fn collect_post_intervals(
    head: u64,
    ring: &[u64; K_POST_RING_SIZE],
    out: &mut [i64],
) -> u32 {
    if out.is_empty() || head < 2 {
        return 0;
    }
    let valid_entries = head.min(K_POST_RING_SIZE as u64);
    let available = valid_entries - 1;
    let cap = out.len() as u32;
    let want = (cap as u64).min(available) as u32;
    let mut written = 0u32;
    let mut prev_ts = ring[((head - 1) % K_POST_RING_SIZE as u64) as usize];
    let mut i = 1u64;
    while i <= want as u64 && written < cap {
        let slot = ((head - 1 - i) % K_POST_RING_SIZE as u64) as usize;
        let ts = ring[slot];
        if ts == 0 || prev_ts == 0 || prev_ts < ts {
            break;
        }
        out[written as usize] = (prev_ts - ts) as i64;
        written += 1;
        prev_ts = ts;
        i += 1;
    }
    written
}

// ---------------------------------------------------------------------------
// Shader loader callback
// ---------------------------------------------------------------------------

struct ShaderBuf(Option<(*mut u8, usize)>);

impl Drop for ShaderBuf {
    fn drop(&mut self) {
        if let Some((p, l)) = self.0.take() {
            if !p.is_null() && l > 0 {
                unsafe { ext::lsfg_shader_free(p, l) };
            }
        }
    }
}

thread_local! {
    static SHADER_BUF: RefCell<ShaderBuf> = const { RefCell::new(ShaderBuf(None)) };
}

unsafe extern "C" fn shader_loader_trampoline(
    name: *const c_char,
    out_len: *mut usize,
    user_data: *mut c_void,
) -> *const u8 {
    SHADER_BUF.with(|b| {
        if let Some((p, l)) = b.borrow_mut().0.take() {
            if !p.is_null() && l > 0 {
                ext::lsfg_shader_free(p, l);
            }
        }
    });
    if !out_len.is_null() {
        *out_len = 0;
    }
    if user_data.is_null() {
        return std::ptr::null();
    }
    let ctx = &*(user_data as *const LoaderCtx);
    let name_ptr = if name.is_null() {
        c"".as_ptr()
    } else {
        name
    };
    let name_str = CStr::from_ptr(name_ptr).to_string_lossy().into_owned();
    let explicit_half = name_str.starts_with("half/");
    let base_name = name_str.strip_prefix("half/").unwrap_or(&name_str);
    // Upstream keeps mipmaps/prepare/generate at full precision; only probe
    // half/ for the 49 shaders that actually have half variants.
    let use_half = (explicit_half || ctx.use_half)
        && CString::new(base_name)
            .map(|c| ext::lsfg_shader_half_variant_exists(c.as_ptr()))
            .unwrap_or(false);
    let half_c = if use_half && !explicit_half {
        CString::new(format!("half/{base_name}")).ok()
    } else {
        None
    };

    let mut len = 0usize;
    let mut ptr = if let Some(c) = half_c.as_ref() {
        ext::lsfg_shader_load_spirv_by_name(ctx.cache_c.as_ptr(), c.as_ptr(), &mut len)
    } else if explicit_half {
        ext::lsfg_shader_load_spirv_by_name(ctx.cache_c.as_ptr(), name_ptr, &mut len)
    } else {
        std::ptr::null_mut()
    };

    if (ptr.is_null() || len == 0) && use_half {
        log_w!(
            "LSFG 4.0 half shader '{}' missing — falling back to full precision",
            name_str
        );
        if !ptr.is_null() && len > 0 {
            ext::lsfg_shader_free(ptr, len);
        }
        ptr = std::ptr::null_mut();
        len = 0;
    }
    if ptr.is_null() || len == 0 {
        if let Ok(full_c) = CString::new(base_name) {
            ptr = ext::lsfg_shader_load_spirv_by_name(
                ctx.cache_c.as_ptr(),
                full_c.as_ptr(),
                &mut len,
            );
        }
    }

    if ptr.is_null() || len == 0 {
        log_e!(
            "LSFG 4.0 shader '{}' missing from cache ({})",
            name_str,
            ctx.cache
        );
        if !ptr.is_null() && len > 0 {
            ext::lsfg_shader_free(ptr, len);
        }
        return std::ptr::null();
    }
    SHADER_BUF.with(|b| {
        b.borrow_mut().0 = Some((ptr, len));
    });
    if !out_len.is_null() {
        *out_len = len;
    }
    ptr as *const u8
}

fn last_error_string() -> String {
    let p = unsafe { ext::lsfg_get_last_error() };
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }
            .to_string_lossy()
            .into_owned()
    }
}

fn free_loader_ctx(wk: &mut WorkerData) {
    if wk.loader_ctx != 0 {
        unsafe {
            drop(Box::from_raw(wk.loader_ctx as *mut LoaderCtx));
        }
        wk.loader_ctx = 0;
    }
}

// ---------------------------------------------------------------------------
// Metrics / pacing helpers
// ---------------------------------------------------------------------------

fn record_overlay_post() {
    ATOMS.posted_frames.fetch_add(1, Ordering::Relaxed);
    let now = now_ns() as u64;
    let slot = (ATOMS.post_ring_head.fetch_add(1, Ordering::Relaxed) % K_POST_RING_SIZE as u64)
        as usize;
    ATOMS.post_ring_timestamps[slot].store(now, Ordering::Relaxed);
}

fn apply_pacing_params_impl(
    target_fps_cap: i32,
    ema_alpha: f32,
    outlier_ratio: f32,
    vsync_slack_ms: f32,
    queue_depth: i32,
) {
    let p = unsafe {
        ext::lsfg_render_apply_pacing(
            target_fps_cap,
            ema_alpha,
            outlier_ratio,
            vsync_slack_ms,
            queue_depth,
        )
    };
    ATOMS
        .target_fps_cap_hz
        .store(p.target_fps_cap, Ordering::Relaxed);
    ATOMS
        .ema_alpha_micro
        .store(p.ema_alpha_micro, Ordering::Relaxed);
    ATOMS
        .outlier_ratio_micro
        .store(p.outlier_ratio_micro, Ordering::Relaxed);
    ATOMS
        .vsync_slack_ns
        .store(p.vsync_slack_ns, Ordering::Relaxed);
    ATOMS.queue_depth.store(p.queue_depth, Ordering::Relaxed);
}

fn load_shizuku_timing_sample() -> (bool, i64, i64, i64) {
    (
        ATOMS.shizuku_timing_enabled.load(Ordering::Relaxed),
        ATOMS
            .shizuku_sample_timestamp_ns
            .load(Ordering::Relaxed),
        ATOMS.shizuku_frame_time_ns.load(Ordering::Relaxed),
        ATOMS
            .shizuku_pacing_jitter_ns
            .load(Ordering::Relaxed),
    )
}

fn sleep_until_vsync_aligned(
    deadline_ns: i64,
    last_posted_ns: i64,
    slot_budget_ns: i64,
) -> i64 {
    unsafe {
        ext::lsfg_render_sleep_until_vsync(
            now_ns(),
            deadline_ns,
            last_posted_ns,
            slot_budget_ns,
            ATOMS.vsync_period_ns.load(Ordering::Relaxed),
            ATOMS.vsync_slack_ns.load(Ordering::Relaxed),
        )
    }
}

fn gpu_method_name_str(method: i32) -> String {
    unsafe {
        let p = ext::lsfg_render_gpu_method_name(method);
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

fn gpu_stage_name_str(stage: i32) -> String {
    unsafe {
        let p = ext::lsfg_render_gpu_stage_name(stage);
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

fn note_gpu_shader_pass_pending(wk: &mut WorkerData) {
    if !wk.gpu_post_processing || wk.gpu_noop_logged {
        return;
    }
    wk.gpu_noop_logged = true;
    log_i!(
        "GPU method {} active stage={} scale={:.2} sharp={:.2} strength={:.2}",
        gpu_method_name_str(wk.gpu_method),
        gpu_stage_name_str(wk.gpu_stage),
        wk.gpu_upscale_factor,
        wk.gpu_sharpness,
        wk.gpu_strength
    );
}

fn destroy_ahb_image_handles(instance: u64, device: u64, img: &mut LsfgAhbImage) {
    unsafe {
        ext::lsfg_ahb_destroy_image(instance, device, img as *mut LsfgAhbImage);
    }
}

fn destroy_ahb_image(wk: &mut WorkerData, img: &mut LsfgAhbImage) {
    let instance = wk.vk_instance;
    let device = wk.vk_device;
    destroy_ahb_image_handles(instance, device, img);
}

fn destroy_ahb_image_field(wk: &mut WorkerData, which: DestroyTarget) {
    let instance = wk.vk_instance;
    let device = wk.vk_device;
    match which {
        DestroyTarget::GpuPostImage => {
            destroy_ahb_image_handles(instance, device, &mut wk.gpu_post_image)
        }
        DestroyTarget::InSlot0 => destroy_ahb_image_handles(instance, device, &mut wk.in_slot[0]),
        DestroyTarget::InSlot1 => destroy_ahb_image_handles(instance, device, &mut wk.in_slot[1]),
    }
}

enum DestroyTarget {
    GpuPostImage,
    InSlot0,
    InSlot1,
}

fn copy_ahb_image(wk: &WorkerData, src: &LsfgAhbImage, dst: &LsfgAhbImage) -> bool {
    unsafe {
        ext::lsfg_vk_copy_image(
            wk.vk_instance,
            wk.vk_device,
            wk.vk_queue,
            wk.vk_family,
            wk.vk_pool,
            src.image,
            src.extent_width,
            src.extent_height,
            dst.image,
            dst.extent_width,
            dst.extent_height,
        ) != 0
    }
}

/// Submits the AHB copy without waiting on the native queue, returning an
/// exportable semaphore fd to be passed as `in_sem` of `lsfg_4_0_present_context`.
/// Returns -1 on failure.
fn copy_ahb_image_async(wk: &WorkerData, src: &LsfgAhbImage, dst: &LsfgAhbImage) -> i32 {
    let mut sem_fd = -1;
    let ok = unsafe {
        ext::lsfg_vk_copy_image_async(
            wk.vk_instance,
            wk.vk_device,
            wk.vk_queue,
            wk.vk_family,
            wk.vk_pool,
            src.image,
            src.extent_width,
            src.extent_height,
            dst.image,
            dst.extent_width,
            dst.extent_height,
            &mut sem_fd,
        ) != 0
    };
    if ok {
        sem_fd
    } else {
        -1
    }
}

fn blit_ahb_image_gpu(wk: &WorkerData, src: &LsfgAhbImage, dst: &LsfgAhbImage) -> bool {
    unsafe {
        ext::lsfg_vk_blit_image(
            wk.vk_instance,
            wk.vk_device,
            wk.vk_queue,
            wk.vk_family,
            wk.vk_pool,
            src.image,
            src.extent_width,
            src.extent_height,
            dst.image,
            dst.extent_width,
            dst.extent_height,
        ) != 0
    }
}

fn gpu_post_process(wk: &WorkerData, src: &LsfgAhbImage, dst: &LsfgAhbImage) -> bool {
    if wk.gpu_post == 0 {
        return false;
    }
    let s = LsfgGpuPostImage {
        image: src.image,
        width: src.extent_width,
        height: src.extent_height,
        format: src.format,
    };
    let d = LsfgGpuPostImage {
        image: dst.image,
        width: dst.extent_width,
        height: dst.extent_height,
        format: dst.format,
    };
    let c = LsfgGpuPostConfig {
        method: wk.gpu_method,
        sharpness: wk.gpu_sharpness,
        strength: wk.gpu_strength,
    };
    unsafe {
        ext::lsfg_gpu_post_process(
            wk.gpu_post as *mut c_void,
            wk.vk_instance,
            wk.vk_device,
            wk.vk_queue,
            wk.vk_family,
            wk.vk_pool,
            &s,
            &d,
            &c,
        ) != 0
    }
}

fn gpu_wants_pre_lsfg(wk: &WorkerData) -> bool {
    wk.gpu_post_processing && wk.gpu_stage == 0
}

fn gpu_wants_post_lsfg(wk: &WorkerData) -> bool {
    wk.gpu_post_processing && wk.gpu_stage != 0
}

fn ensure_gpu_post_image(wk: &mut WorkerData, width: u32, height: u32) -> bool {
    if !wk.gpu_post_image.ahb.is_null()
        && wk.gpu_post_image.extent_width == width
        && wk.gpu_post_image.extent_height == height
    {
        return true;
    }
    destroy_ahb_image_field(wk, DestroyTarget::GpuPostImage);
    let instance = wk.vk_instance;
    let physical = wk.vk_physical;
    let device = wk.vk_device;
    let rc = unsafe {
        ext::lsfg_ahb_create_image(
            instance,
            physical,
            device,
            width,
            height,
            vk::Format::R8G8B8A8_UNORM.as_raw(),
            &mut wk.gpu_post_image,
        )
    };
    if rc != 0 {
        log_w!(
            "GPU post-process intermediate allocation failed rc={} size={}x{}",
            rc,
            width,
            height
        );
        return false;
    }
    true
}

/// Processes a capture into an in_slot AHB. `want_async_sem` requests the
/// no-queue_wait_idle copy with an exported semaphore fd; returns `Some(fd)`
/// on success (`fd == -1` for synchronous paths).
fn process_real_frame_into_slot(
    wk: &mut WorkerData,
    src: &LsfgAhbImage,
    dst: &LsfgAhbImage,
    want_async_sem: bool,
) -> Option<i32> {
    if !gpu_wants_pre_lsfg(wk) {
        if want_async_sem {
            return Some(copy_ahb_image_async(wk, src, dst));
        }
        return copy_ahb_image(wk, src, dst).then_some(-1);
    }
    note_gpu_shader_pass_pending(wk);
    if gpu_post_process(wk, src, dst) {
        return Some(-1);
    }
    log_w!("GPU pre-LSFG processing failed; falling back to Vulkan linear blit");
    if blit_ahb_image_gpu(wk, src, dst) {
        return Some(-1);
    }
    log_w!("GPU pre-LSFG fallback failed; falling back to raw copy");
    copy_ahb_image(wk, src, dst).then_some(-1)
}

fn init_in_slot_image_layout(wk: &WorkerData, image: u64) {
    unsafe {
        ext::lsfg_vk_init_in_slot_image_layout(
            wk.vk_instance,
            wk.vk_device,
            wk.vk_queue,
            wk.vk_family,
            wk.vk_pool,
            image,
        );
    }
    log_i!(
        "initInSlotImageLayout: image=0x{:x} initialized to GENERAL/EXTERNAL",
        image
    );
}

// ---------------------------------------------------------------------------
// Framegen init / context
// ---------------------------------------------------------------------------

fn init_framegen(wk: &mut WorkerData, cache_dir: *const c_char) -> bool {
    let cache = if cache_dir.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(cache_dir) }
            .to_string_lossy()
            .into_owned()
    };
    let cache_c = CString::new(cache.as_str()).unwrap_or_else(|_| CString::new("").unwrap());

    let half_available = unsafe { ext::lsfg_shader_fp16_available(cache_c.as_ptr()) };
    let use_half = wk.framegen_fp16 && half_available;
    if wk.framegen_fp16 && !use_half {
        log_w!(
            "LSFG 4.0 half-precision shaders requested but half/ cache is incomplete in {} — falling back to full precision",
            cache
        );
    }
    if use_half {
        log_i!("Loading LSFG 4.0 framegen shaders from half/ SPIR-V cache (lsfg-vk.dll)");
    } else {
        log_i!("Loading LSFG 4.0 framegen shaders from full-precision SPIR-V cache (lsfg-vk.dll)");
    }

    if wk.loader_ctx != 0 {
        free_loader_ctx(wk);
    }
    let ctx = Box::new(LoaderCtx {
        cache: cache.clone(),
        cache_c,
        use_half,
    });
    let ctx_ptr = Box::into_raw(ctx);
    wk.loader_ctx = ctx_ptr as usize;

    if !cache.is_empty() {
        let pc = format!("/framegen_pcache_{:016x}.bin", wk.device_uuid);
        let full = format!("{}{}", cache, pc);
        if let Ok(c) = CString::new(full) {
            unsafe { ext::lsfg_set_pipeline_cache_path(c.as_ptr()) };
        }
    }

    let rc = unsafe {
        ext::lsfg_4_0_initialize(
            wk.device_uuid,
            if wk.hdr { 1 } else { 0 },
            wk.flow_scale,
            wk.multiplier as u64,
            Some(shader_loader_trampoline),
            ctx_ptr as *mut c_void,
        )
    };
    if rc != 0 {
        let msg = last_error_string();
        let what = if msg.is_empty() {
            "framegen error".to_string()
        } else {
            msg
        };
        log_e!(
            "LSFG 4.0::initialize threw: {} — likely missing extension or shader. Continuing in capture-only mode.",
            what
        );
        free_loader_ctx(wk);
        return false;
    }
    true
}

fn create_framegen_context(wk: &mut WorkerData) -> Option<i32> {
    if wk.in_slot[0].ahb.is_null() || wk.in_slot[1].ahb.is_null() {
        log_e!("Input AhbImages have no AHB pointer");
        return None;
    }
    let mut out_ahbs: Vec<*mut c_void> = Vec::with_capacity(wk.outputs.len());
    for o in &wk.outputs {
        if o.ahb.is_null() {
            log_e!("Output AhbImage missing AHB pointer");
            return None;
        }
        out_ahbs.push(o.ahb);
    }
    let in0 = wk.in_slot[0].ahb;
    let in1 = wk.in_slot[1].ahb;
    let w = wk.in_slot[0].extent_width;
    let h = wk.in_slot[0].extent_height;
    let fmt = wk.in_slot[0].format;
    let out_ptr = if out_ahbs.is_empty() {
        std::ptr::null()
    } else {
        out_ahbs.as_ptr()
    };
    let id = unsafe {
        ext::lsfg_4_0_create_context_from_ahb(in0, in1, out_ptr, out_ahbs.len(), w, h, fmt)
    };
    if id <= 0 {
        let msg = last_error_string();
        let what = if msg.is_empty() {
            "framegen error".to_string()
        } else {
            msg
        };
        log_e!("createContextFromAHB threw: {}", what);
        return None;
    }
    Some(id)
}

// ---------------------------------------------------------------------------
// Vulkan swapchain helpers
// ---------------------------------------------------------------------------

unsafe fn destroy_swapchain_parts(vk: Option<&VkSession>, swap: &mut SwapchainState) {
    if let Some(vk) = vk {
        let _ = vk.device.device_wait_idle();
        for s in swap.acquire_sems.drain(..) {
            if s != vk::Semaphore::null() {
                vk.device.destroy_semaphore(s, None);
            }
        }
        for s in swap.render_sems.drain(..) {
            if s != vk::Semaphore::null() {
                vk.device.destroy_semaphore(s, None);
            }
        }
    } else {
        swap.acquire_sems.clear();
        swap.render_sems.clear();
    }
    swap.images.clear();
    swap.acquire_cursor = 0;
    swap.out_of_date = false;
    swap.disabled_for_session = false;

    if let Some(vk) = vk {
        if swap.swapchain != vk::SwapchainKHR::null() {
            let swapchain_api = ash::khr::swapchain::Device::new(&vk.instance, &vk.device);
            swapchain_api.destroy_swapchain(swap.swapchain, None);
            swap.swapchain = vk::SwapchainKHR::null();
        }
        if swap.surface != vk::SurfaceKHR::null()
            && vk.instance.handle() != vk::Instance::null()
        {
            let surface_api = ash::khr::surface::Instance::new(&vk.entry, &vk.instance);
            surface_api.destroy_surface(swap.surface, None);
            swap.surface = vk::SurfaceKHR::null();
        }
    }
    swap.extent = vk::Extent2D {
        width: 0,
        height: 0,
    };
    swap.format = vk::Format::UNDEFINED;
}

unsafe fn destroy_swapchain(sh: &mut SharedInner) {
    let SharedInner { vk, swap, .. } = sh;
    destroy_swapchain_parts(vk.as_ref(), swap);
}

unsafe fn create_swapchain(sh: &mut SharedInner) -> bool {
    let has_swapchain = sh.vk.as_ref().map_or(false, |v| v.has_swapchain);
    log_i!(
        "createSwapchain: enter outWindow=0x{:x} hasSwapchain={} enable={} cpuTainted={}",
        sh.out_window,
        has_swapchain as i32,
        K_ENABLE_WSI_SWAPCHAIN as i32,
        sh.window_cpu_producer_locked as i32
    );
    destroy_swapchain(sh);
    if !K_ENABLE_WSI_SWAPCHAIN {
        return false;
    }
    if !has_swapchain {
        return false;
    }
    if sh.out_window == 0 {
        return false;
    }
    if sh
        .vk
        .as_ref()
        .map_or(true, |v| v.instance.handle() == vk::Instance::null())
    {
        return false;
    }
    if sh.window_cpu_producer_locked {
        log_i!("createSwapchain: skipping — window already bound to CPU producer this session");
        return false;
    }

    let SharedInner {
        vk,
        swap,
        out_window,
        out_width,
        out_height,
        window_cpu_producer_locked,
        ..
    } = sh;
    let Some(vk_ref) = vk.as_ref() else {
        return false;
    };
    let window_ptr = *out_window as *mut c_void;

    let android_surface = ash::khr::android_surface::Instance::new(&vk_ref.entry, &vk_ref.instance);
    log_i!("createSwapchain: calling vkCreateAndroidSurfaceKHR");
    let sci = vk::AndroidSurfaceCreateInfoKHR {
        window: window_ptr as *mut _,
        ..Default::default()
    };
    let surface = match android_surface.create_android_surface(&sci, None) {
        Ok(s) => s,
        Err(e) => {
            if e == vk::Result::ERROR_NATIVE_WINDOW_IN_USE_KHR {
                *window_cpu_producer_locked = true;
                log_w!(
                    "vkCreateAndroidSurfaceKHR: window in use by CPU producer (rc={}) — WSI disabled for this surface; using CPU blit",
                    e.as_raw()
                );
            } else {
                log_w!(
                    "vkCreateAndroidSurfaceKHR failed (rc={}) — falling back to CPU blit",
                    e.as_raw()
                );
            }
            swap.surface = vk::SurfaceKHR::null();
            return false;
        }
    };
    swap.surface = surface;
    log_i!("createSwapchain: surface=0x{:x}", surface.as_raw());

    let surface_api = ash::khr::surface::Instance::new(&vk_ref.entry, &vk_ref.instance);
    let can_present = match surface_api.get_physical_device_surface_support(
        vk_ref.physical_device,
        vk_ref.compute_family_idx,
        surface,
    ) {
        Ok(b) => b,
        Err(e) => {
            log_i!(
                "createSwapchain: surfaceSupport rc={} canPresent=0",
                e.as_raw()
            );
            destroy_swapchain_parts(Some(vk_ref), swap);
            return false;
        }
    };
    log_i!(
        "createSwapchain: surfaceSupport rc=0 canPresent={}",
        can_present as i32
    );
    if !can_present {
        log_w!(
            "compute queue family {} cannot present on this surface — fall back to CPU blit",
            vk_ref.compute_family_idx
        );
        destroy_swapchain_parts(Some(vk_ref), swap);
        return false;
    }

    let caps = match surface_api.get_physical_device_surface_capabilities(
        vk_ref.physical_device,
        surface,
    ) {
        Ok(c) => c,
        Err(_) => {
            log_w!("vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed");
            destroy_swapchain_parts(Some(vk_ref), swap);
            return false;
        }
    };

    let fmts = surface_api
        .get_physical_device_surface_formats(vk_ref.physical_device, surface)
        .unwrap_or_default();
    let mut chosen = vk::SurfaceFormatKHR {
        format: vk::Format::R8G8B8A8_UNORM,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    };
    let mut have_chosen = false;
    for f in fmts.iter().copied() {
        if f.format == vk::Format::R8G8B8A8_UNORM || f.format == vk::Format::R8G8B8A8_SRGB {
            chosen = f;
            have_chosen = true;
            break;
        }
    }
    if !have_chosen {
        if let Some(first) = fmts.first() {
            chosen = *first;
        }
    }

    let present_mode = vk::PresentModeKHR::FIFO;
    let mut image_count = caps.min_image_count + 1;
    if caps.max_image_count > 0 && image_count > caps.max_image_count {
        image_count = caps.max_image_count;
    }
    if image_count < 2 {
        image_count = 2;
    }

    let mut extent = caps.current_extent;
    if extent.width == 0 || extent.width == u32::MAX {
        extent.width = if *out_width > 0 { *out_width } else { 1920 };
    }
    if extent.height == 0 || extent.height == u32::MAX {
        extent.height = if *out_height > 0 { *out_height } else { 1080 };
    }

    if !caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_DST)
    {
        log_w!(
            "swapchain surface does not advertise TRANSFER_DST usage — falling back to CPU blit"
        );
        destroy_swapchain_parts(Some(vk_ref), swap);
        return false;
    }

    let sci2 = vk::SwapchainCreateInfoKHR {
        surface,
        min_image_count: image_count,
        image_format: chosen.format,
        image_color_space: chosen.color_space,
        image_extent: extent,
        image_array_layers: 1,
        image_usage: vk::ImageUsageFlags::TRANSFER_DST,
        image_sharing_mode: vk::SharingMode::EXCLUSIVE,
        pre_transform: caps.current_transform,
        composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
        present_mode,
        clipped: vk::TRUE,
        ..Default::default()
    };
    log_i!(
        "createSwapchain: vkCreateSwapchainKHR fmt={} extent={}x{} imageCount={}",
        chosen.format.as_raw(),
        extent.width,
        extent.height,
        image_count
    );
    let swapchain_api = ash::khr::swapchain::Device::new(&vk_ref.instance, &vk_ref.device);
    let swapchain = match swapchain_api.create_swapchain(&sci2, None) {
        Ok(sc) => sc,
        Err(_) => {
            log_w!("vkCreateSwapchainKHR failed");
            destroy_swapchain_parts(Some(vk_ref), swap);
            return false;
        }
    };
    swap.swapchain = swapchain;
    log_i!("createSwapchain: swapchain=0x{:x}", swapchain.as_raw());

    let images = match swapchain_api.get_swapchain_images(swapchain) {
        Ok(v) => v,
        Err(_) => {
            log_w!("vkGetSwapchainImagesKHR failed");
            destroy_swapchain_parts(Some(vk_ref), swap);
            return false;
        }
    };
    let real_count = images.len();
    swap.images = images;

    let sem_info = vk::SemaphoreCreateInfo::default();
    swap.acquire_sems = Vec::with_capacity(real_count + 1);
    for _ in 0..(real_count + 1) {
        match vk_ref.device.create_semaphore(&sem_info, None) {
            Ok(s) => swap.acquire_sems.push(s),
            Err(_) => {
                log_w!("vkCreateSemaphore(acquire) failed");
                destroy_swapchain_parts(Some(vk_ref), swap);
                return false;
            }
        }
    }
    swap.render_sems = Vec::with_capacity(real_count);
    for _ in 0..real_count {
        match vk_ref.device.create_semaphore(&sem_info, None) {
            Ok(s) => swap.render_sems.push(s),
            Err(_) => {
                log_w!("vkCreateSemaphore(render) failed");
                destroy_swapchain_parts(Some(vk_ref), swap);
                return false;
            }
        }
    }

    swap.extent = extent;
    swap.format = chosen.format;
    swap.acquire_cursor = 0;
    swap.out_of_date = false;
    log_i!(
        "Swapchain ready: {}x{} fmt={} images={} mode=FIFO",
        extent.width,
        extent.height,
        chosen.format.as_raw(),
        real_count
    );
    true
}

unsafe fn blit_output_to_swapchain(sh: &mut SharedInner, src: LsfgAhbImage) -> bool {
    if sh.swap.swapchain == vk::SwapchainKHR::null() {
        return false;
    }
    if src.image == 0 {
        return false;
    }
    if sh.swap.out_of_date {
        if !create_swapchain(sh) {
            return false;
        }
    }
    if sh.swap.acquire_sems.is_empty() {
        return false;
    }

    let SharedInner { vk, swap, .. } = sh;
    let Some(vk) = vk.as_mut() else {
        return false;
    };

    let acquire_sem = swap.acquire_sems[swap.acquire_cursor as usize];
    let sem_count = swap.acquire_sems.len() as u32;
    swap.acquire_cursor = (swap.acquire_cursor + 1) % sem_count;

    let swapchain_api = ash::khr::swapchain::Device::new(&vk.instance, &vk.device);
    let acquire_res = swapchain_api.acquire_next_image(
        swap.swapchain,
        500_000_000,
        acquire_sem,
        vk::Fence::null(),
    );
    let image_idx = match acquire_res {
        Ok((idx, _suboptimal)) => idx,
        Err(e) => {
            if e == vk::Result::ERROR_OUT_OF_DATE_KHR {
                swap.out_of_date = true;
                return false;
            }
            log_w!("vkAcquireNextImageKHR returned {}", e.as_raw());
            swap.acquire_timeout_streak = swap.acquire_timeout_streak.saturating_add(1);
            swap.success_streak = 0;
            let stall_now = now_ns();
            if !swap.stall_episode {
                swap.stall_episode = true;
                swap.stall_episode_start_ns = stall_now;
            }
            let episode_sec =
                (stall_now - swap.stall_episode_start_ns) as f32 / 1_000_000_000.0;
            if swap.acquire_timeout_streak >= 4 {
                log_w!(
                    "swapchain stalled after {} acquire timeouts - forcing recreate (episode {:.1}s)",
                    swap.acquire_timeout_streak,
                    episode_sec
                );
                swap.acquire_timeout_streak = 0;
                swap.out_of_date = true;
            }
            if episode_sec >= 5.0 {
                if !ATOMS.output_stalled.swap(true, Ordering::Relaxed) {
                    log_w!(
                        "output stalled for {:.1}s despite recreates - requesting session end",
                        episode_sec
                    );
                }
            }
            return false;
        }
    };

    swap.acquire_timeout_streak = 0;
    swap.success_streak = swap.success_streak.saturating_add(1);
    if swap.success_streak >= 30 && swap.stall_episode {
        swap.stall_episode = false;
        log_i!("swapchain recovered after stall episode");
    }
    ATOMS.output_stalled.store(false, Ordering::Relaxed);

    if image_idx as usize >= swap.images.len() {
        log_w!(
            "vkAcquireNextImageKHR returned OOB index {} (size {})",
            image_idx,
            swap.images.len()
        );
        return false;
    }

    let Some((cb, fence)) = vk.acquire_command_ring() else {
        return false;
    };
    let bi = vk::CommandBufferBeginInfo {
        flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
        ..Default::default()
    };
    let _ = vk.device.begin_command_buffer(cb, &bi);

    let src_image = vk::Image::from_raw(src.image);
    let dst_image = swap.images[image_idx as usize];
    let subresource_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let foreign = vk::QUEUE_FAMILY_EXTERNAL;
    let src_acquire = vk::ImageMemoryBarrier {
        src_access_mask: vk::AccessFlags::empty(),
        dst_access_mask: vk::AccessFlags::TRANSFER_READ,
        // All AHBs stay in GENERAL/FOREIGN across the framegen bridge and
        // copy_ahb_image. Declaring UNDEFINED here discards their contents.
        old_layout: vk::ImageLayout::GENERAL,
        new_layout: vk::ImageLayout::GENERAL,
        src_queue_family_index: foreign,
        dst_queue_family_index: vk.compute_family_idx,
        image: src_image,
        subresource_range,
        ..Default::default()
    };
    let dst_to_transfer = vk::ImageMemoryBarrier {
        src_access_mask: vk::AccessFlags::empty(),
        dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
        old_layout: vk::ImageLayout::UNDEFINED,
        new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        image: dst_image,
        subresource_range,
        ..Default::default()
    };
    let pre = [src_acquire, dst_to_transfer];
    vk.device.cmd_pipeline_barrier(
        cb,
        vk::PipelineStageFlags::TOP_OF_PIPE,
        vk::PipelineStageFlags::TRANSFER,
        vk::DependencyFlags::empty(),
        &[],
        &[],
        &pre,
    );

    if src.extent_width == swap.extent.width && src.extent_height == swap.extent.height {
        if !LOGGED_BLIT_MODE.swap(true, Ordering::Relaxed) {
            log_w!("blitOutputToSwapchain: 1:1 scale detected. Using FAST-PATH vkCmdCopyImage.");
        }
        let region = vk::ImageCopy {
            src_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            src_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            extent: vk::Extent3D {
                width: src.extent_width,
                height: src.extent_height,
                depth: 1,
            },
        };
        vk.device.cmd_copy_image(
            cb,
            src_image,
            vk::ImageLayout::GENERAL,
            dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
    } else {
        if !LOGGED_BLIT_MODE.swap(true, Ordering::Relaxed) {
            log_w!(
                "blitOutputToSwapchain: Scaled output detected ({}x{} -> {}x{}). Using VK_FILTER_LINEAR vkCmdBlitImage.",
                src.extent_width,
                src.extent_height,
                swap.extent.width,
                swap.extent.height
            );
        }
        let region = vk::ImageBlit {
            src_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            src_offsets: [
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: src.extent_width as i32,
                    y: src.extent_height as i32,
                    z: 1,
                },
            ],
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            dst_offsets: [
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: swap.extent.width as i32,
                    y: swap.extent.height as i32,
                    z: 1,
                },
            ],
        };
        vk.device.cmd_blit_image(
            cb,
            src_image,
            vk::ImageLayout::GENERAL,
            dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
            vk::Filter::LINEAR,
        );
    }

    let src_release = vk::ImageMemoryBarrier {
        src_access_mask: vk::AccessFlags::TRANSFER_READ,
        dst_access_mask: vk::AccessFlags::empty(),
        old_layout: vk::ImageLayout::GENERAL,
        new_layout: vk::ImageLayout::GENERAL,
        src_queue_family_index: vk.compute_family_idx,
        dst_queue_family_index: foreign,
        image: src_image,
        subresource_range,
        ..Default::default()
    };
    let dst_to_present = vk::ImageMemoryBarrier {
        src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
        dst_access_mask: vk::AccessFlags::empty(),
        old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        new_layout: vk::ImageLayout::PRESENT_SRC_KHR,
        src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        image: dst_image,
        subresource_range,
        ..Default::default()
    };
    let post = [src_release, dst_to_present];
    vk.device.cmd_pipeline_barrier(
        cb,
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
        vk::DependencyFlags::empty(),
        &[],
        &[],
        &post,
    );
    let _ = vk.device.end_command_buffer(cb);

    let render_sem = swap.render_sems[image_idx as usize];
    let wait_stage = vk::PipelineStageFlags::TRANSFER;
    let si = vk::SubmitInfo {
        wait_semaphore_count: 1,
        p_wait_semaphores: &acquire_sem,
        p_wait_dst_stage_mask: &wait_stage,
        command_buffer_count: 1,
        p_command_buffers: &cb,
        signal_semaphore_count: 1,
        p_signal_semaphores: &render_sem,
        ..Default::default()
    };
    if vk
        .device
        .queue_submit(vk.compute_queue, &[si], fence)
        .is_err()
    {
        log_w!("vkQueueSubmit(swapchain blit) failed");
        return false;
    }
    for i in 0..K_COMMAND_RING_SIZE {
        if vk.ring_fences[i] == fence {
            vk.ring_fence_armed[i] = true;
            break;
        }
    }

    let swapchain_handle = swap.swapchain;
    let pi = vk::PresentInfoKHR {
        wait_semaphore_count: 1,
        p_wait_semaphores: &render_sem,
        swapchain_count: 1,
        p_swapchains: &swapchain_handle,
        p_image_indices: &image_idx,
        ..Default::default()
    };
    match swapchain_api.queue_present(vk.compute_queue, &pi) {
        Ok(suboptimal) => {
            if suboptimal {
                swap.out_of_date = true;
            }
            record_overlay_post();
        }
        Err(e) if e == vk::Result::ERROR_OUT_OF_DATE_KHR => {
            swap.out_of_date = true;
            record_overlay_post();
        }
        Err(e) => {
            log_w!("vkQueuePresentKHR returned {}", e.as_raw());
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Output blit (WSI fast path + CPU fallback)
// ---------------------------------------------------------------------------

unsafe fn blit_output_to_window(wk: &mut WorkerData, out: LsfgAhbImage, allow_gpu_post: bool) {
    if out.ahb.is_null() {
        return;
    }
    {
        let sh = shared();
        if sh.out_window == 0 {
            return;
        }
    }

    if allow_gpu_post && gpu_wants_post_lsfg(wk) {
        note_gpu_shader_pass_pending(wk);
        let scaled_w = (out.extent_width as f32 * wk.gpu_upscale_factor)
            .round()
            .max(1.0) as u32;
        let scaled_h = (out.extent_height as f32 * wk.gpu_upscale_factor)
            .round()
            .max(1.0) as u32;
        if ensure_gpu_post_image(wk, scaled_w, scaled_h) {
            let gpu_img = wk.gpu_post_image;
            if gpu_post_process(wk, &out, &gpu_img) {
                blit_output_to_window(wk, gpu_img, false);
                return;
            }
        }
        log_w!("GPU post-process failed; falling back to direct overlay blit");
    }

    let cpu_post_active = ATOMS.npu_post_processing.load(Ordering::Relaxed)
        || ATOMS.cpu_post_processing.load(Ordering::Relaxed);
    let wsi_candidate = {
        let sh = shared();
        K_ENABLE_WSI_SWAPCHAIN
            && !cpu_post_active
            && sh.vk.as_ref().map_or(false, |v| v.has_swapchain)
            && !sh.swap.disabled_for_session
    };
    if wsi_candidate {
        let mut sh = shared();
        if sh.swap.swapchain == vk::SwapchainKHR::null() {
            if !create_swapchain(&mut sh) {
                sh.swap.disabled_for_session = true;
                log_i!("WSI blit unavailable on this surface — using CPU blit for session");
            }
        }
        if sh.swap.swapchain != vk::SwapchainKHR::null() {
            if blit_output_to_swapchain(&mut sh, out) {
                return;
            }
            return;
        }
    }

    let mut sh = shared();
    if sh.out_window == 0 {
        return;
    }
    let out_window = sh.out_window as *mut c_void;

    let npu_scale = if ATOMS.npu_post_processing.load(Ordering::Relaxed)
        && wk.npu_upscale_factor == 2
    {
        2u32
    } else {
        1u32
    };
    let target_w = out.extent_width * npu_scale;
    let target_h = out.extent_height * npu_scale;
    if target_w != sh.win_geom_w
        || target_h != sh.win_geom_h
        || sh.win_geom_fmt != WINDOW_FORMAT_RGBA_8888
    {
        ext::ANativeWindow_setBuffersGeometry(
            out_window,
            target_w as i32,
            target_h as i32,
            WINDOW_FORMAT_RGBA_8888,
        );
        sh.win_geom_w = target_w;
        sh.win_geom_h = target_h;
        sh.win_geom_fmt = WINDOW_FORMAT_RGBA_8888;
        log_i!(
            "blitOutputToWindow: setBuffersGeometry {}x{} fmt=RGBA8888",
            target_w,
            target_h
        );
    }

    let mut desc = AhbDesc::default();
    ext::AHardwareBuffer_describe(out.ahb, &mut desc);

    let mut src_ptr: *mut c_void = std::ptr::null_mut();
    if ext::AHardwareBuffer_lock(
        out.ahb,
        AHB_USAGE_CPU_READ_RARELY,
        -1,
        std::ptr::null(),
        &mut src_ptr,
    ) != 0
        || src_ptr.is_null()
    {
        log_w!("AHardwareBuffer_lock(read) failed on output");
        return;
    }
    let src_stride_bytes = desc.stride * 4;

    let mut luma_sum: u64 = 0;
    let mut alpha_sum: u64 = 0;
    let mut samples: u32 = 0;
    {
        let src_bytes = src_ptr as *const u8;
        let s_w = desc.width.min(32);
        let s_h = desc.height.min(18);
        for sy in 0..s_h {
            let y = if s_h > 1 {
                (sy * (desc.height - 1)) / (s_h - 1)
            } else {
                0
            };
            for sx in 0..s_w {
                let x = if s_w > 1 {
                    (sx * (desc.width - 1)) / (s_w - 1)
                } else {
                    0
                };
                let p = src_bytes.add((y * src_stride_bytes + x * 4) as usize);
                let b0 = *p as u32;
                let b1 = *p.add(1) as u32;
                let b2 = *p.add(2) as u32;
                let b3 = *p.add(3) as u64;
                luma_sum += ((77u32 * b0 + 150u32 * b1 + 29u32 * b2) >> 8) as u64;
                alpha_sum += b3;
                samples += 1;
            }
        }
    }
    let avg_luma = if samples > 0 {
        (luma_sum / samples as u64) as u32
    } else {
        0
    };
    let avg_alpha = if samples > 0 {
        (alpha_sum / samples as u64) as u32
    } else {
        0
    };

    {
        let idx = ATOMS.blit_log_count.fetch_add(1, Ordering::Relaxed);
        if idx < 30 {
            log_i!(
                "blit #{} src={}x{} stride={} avgLuma={} avgAlpha={} outWindow={}x{}",
                idx + 1,
                desc.width,
                desc.height,
                desc.stride,
                avg_luma,
                avg_alpha,
                sh.out_width,
                sh.out_height
            );
        }
    }

    const LUMA_GATE_OPEN_THRESHOLD: u32 = 18;
    const LUMA_GATE_FORCE_OPEN_AFTER: u32 = 120;
    if !sh.luma_gate_open {
        if avg_luma >= LUMA_GATE_OPEN_THRESHOLD {
            sh.luma_gate_open = true;
            log_i!(
                "blitOutputToWindow: luma gate opened after {} dark frames (luma={})",
                sh.luma_gate_dark_count,
                avg_luma
            );
        } else if sh.luma_gate_dark_count >= LUMA_GATE_FORCE_OPEN_AFTER {
            sh.luma_gate_open = true;
            log_w!(
                "blitOutputToWindow: luma gate force-opened after {} dark frames (luma={}) — content may be very dim or feedback loop",
                sh.luma_gate_dark_count,
                avg_luma
            );
        } else {
            sh.luma_gate_dark_count += 1;
            if sh.luma_gate_dark_count <= 5 || sh.luma_gate_dark_count % 300 == 0 {
                log_i!(
                    "blitOutputToWindow: dark frame suppressed (luma={} count={}) — overlay transparent",
                    avg_luma,
                    sh.luma_gate_dark_count
                );
            }
            ext::AHardwareBuffer_unlock(out.ahb, std::ptr::null_mut());
            return;
        }
    }

    let mut dst = ANativeWindowBuffer::default();
    if ext::ANativeWindow_lock(out_window, &mut dst, std::ptr::null_mut()) != 0 {
        ext::AHardwareBuffer_unlock(out.ahb, std::ptr::null_mut());
        log_w!("ANativeWindow_lock failed");
        return;
    }
    sh.window_cpu_producer_locked = true;
    let dst_stride_bytes = dst.stride as u32 * 4;

    let src_bytes = src_ptr as *const u8;
    let dest_bytes = dst.bits as *mut u8;
    if gpu_wants_post_lsfg(wk) {
        note_gpu_shader_pass_pending(wk);
    }
    let mut npu_posted = false;
    let mut produced_w = desc.width;
    let mut produced_h = desc.height;
    if ATOMS.npu_post_processing.load(Ordering::Relaxed) && wk.npu_post != 0 {
        let post_cfg = LsfgNnapiPostConfig {
            preset: wk.npu_preset,
            upscale_factor: wk.npu_upscale_factor,
            amount: wk.npu_amount,
            radius: wk.npu_radius,
            threshold: wk.npu_threshold,
            fp16: if wk.npu_fp16 { 1 } else { 0 },
        };
        let handle = wk.npu_post as *mut c_void;
        let configured = ext::lsfg_nnapi_post_configure(
            handle,
            desc.width,
            desc.height,
            &post_cfg,
        ) != 0;
        let out_w = ext::lsfg_nnapi_post_output_width(handle as *const c_void);
        let out_h = ext::lsfg_nnapi_post_output_height(handle as *const c_void);
        if configured
            && out_w <= dst.width as u32
            && out_h <= dst.height as u32
        {
            npu_posted = ext::lsfg_nnapi_post_process_rgba8888(
                handle,
                src_bytes,
                src_stride_bytes,
                dest_bytes,
                dst_stride_bytes,
            ) != 0;
            if npu_posted {
                produced_w = ext::lsfg_nnapi_post_output_width(handle as *const c_void);
                produced_h = ext::lsfg_nnapi_post_output_height(handle as *const c_void);
            }
        }
        if !npu_posted && wk.npu_preset != 0 {
            log_w!("NPU post-process failed; disabling NPU category for this session");
            ATOMS.npu_post_processing.store(false, Ordering::Relaxed);
            ext::lsfg_nnapi_post_reset(handle);
        }
    }

    if !npu_posted {
        let copy_w = desc.width.min(dst.width as u32);
        let copy_h = desc.height.min(dst.height as u32);
        for y in 0..copy_h as usize {
            let s_row = src_bytes.add(y * src_stride_bytes as usize) as *const u32;
            let d_row = dest_bytes.add(y * dst_stride_bytes as usize) as *mut u32;
            for x in 0..copy_w as usize {
                *d_row.add(x) = *s_row.add(x) | 0xFF00_0000;
            }
        }
        produced_w = copy_w;
        produced_h = copy_h;
    }

    if ATOMS.cpu_post_processing.load(Ordering::Relaxed) && wk.cpu_post != 0 {
        let cpu_cfg = LsfgCpuPostConfig {
            preset: wk.cpu_preset,
            strength: wk.cpu_strength,
            saturation: wk.cpu_saturation,
            vibrance: wk.cpu_vibrance,
            vignette: wk.cpu_vignette,
        };
        let handle = wk.cpu_post as *mut c_void;
        let active = ext::lsfg_cpu_post_configure(
            handle,
            produced_w,
            produced_h,
            &cpu_cfg,
        ) != 0;
        if active {
            ext::lsfg_cpu_post_process(
                handle,
                dest_bytes,
                dst_stride_bytes,
                dest_bytes,
                dst_stride_bytes,
                produced_w,
                produced_h,
            );
        }
    }

    let post_result = ext::ANativeWindow_unlockAndPost(out_window);
    if post_result != 0 {
        log_w!(
            "ANativeWindow_unlockAndPost failed: {} (blit will not appear)",
            post_result
        );
    }
    ext::AHardwareBuffer_unlock(out.ahb, std::ptr::null_mut());
    record_overlay_post();
}

// ---------------------------------------------------------------------------
// Worker thread
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct ProfileAccum {
    copy_ns: i64,
    present_ns: i64,
    wait_idle_ns: i64,
    blit_ns: i64,
    total_ns: i64,
    queue_ns: i64,
    capture_to_display_ns: i64,
    blit_count: u32,
    samples: u32,
}

/// Diagnostic CPU-side AHB luma sampling. Disabled by default: locking an AHB
/// that is imported into Vulkan can disturb GPU/external cache coherency on
/// Adreno and corrupt framegen inputs/outputs. Set to true only for diagnosis.
const DIAG_LUMA: bool = false;

unsafe fn sample_ahb_luma(ahb: *mut c_void, label: &str) {
    if !DIAG_LUMA {
        return;
    }
    let mut d = AhbDesc::default();
    ext::AHardwareBuffer_describe(ahb, &mut d);
    let mut ptr: *mut c_void = std::ptr::null_mut();
    if ext::AHardwareBuffer_lock(
        ahb,
        AHB_USAGE_CPU_READ_RARELY,
        -1,
        std::ptr::null(),
        &mut ptr,
    ) != 0
        || ptr.is_null()
    {
        log_i!("{}: lock failed", label);
        return;
    }
    let b = ptr as *const u8;
    let stride = d.stride * 4;
    let mut sum: u64 = 0;
    for row in 0..4u32 {
        for col in 0..4u32 {
            let y = row * d.height / 4;
            let x = col * d.width / 4;
            let p = b.add((y * stride + x * 4) as usize);
            sum += ((77u32 * *p as u32 + 150u32 * *p.add(1) as u32 + 29u32 * *p.add(2) as u32)
                >> 8) as u64;
        }
    }
    log_i!(
        "{}: {}x{} stride={} luma={}",
        label,
        d.width,
        d.height,
        d.stride,
        sum / 16
    );
    ext::AHardwareBuffer_unlock(ahb, std::ptr::null_mut());
}

unsafe fn worker_thread() {
    let mut prev_capture_timestamp_ns: i64 = 0;
    let mut have_prev_capture_timestamp = false;
    let mut cadence = CaptureCadence::new();
    let mut prof = ProfileAccum::default();
    const PROFILE_WINDOW: u32 = 60;

    {
        let mut sh = shared();
        if !sh.pending.is_empty() {
            log_i!(
                "workerThread: draining {} stale init frames",
                sh.pending.len()
            );
            for pf in sh.pending.drain(..) {
                if pf.ahb != 0 {
                    ext::AHardwareBuffer_release(pf.ahb as *mut c_void);
                }
            }
        }
    }

    let mut wk = worker();
    loop {
        let pending_frame = {
            let mut sh = shared();
            loop {
                if sh.stop_requested || !sh.pending.is_empty() {
                    break;
                }
                sh = PENDING_CV.wait(sh).unwrap_or_else(|e| e.into_inner());
            }
            if sh.stop_requested {
                for pf in sh.pending.drain(..) {
                    if pf.ahb != 0 {
                        ext::AHardwareBuffer_release(pf.ahb as *mut c_void);
                    }
                }
                return;
            }
            sh.pending.pop_front().unwrap()
        };

        let frame_work_started_ns = now_ns();
        prof.queue_ns += frame_work_started_ns - pending_frame.queued_at_ns;
        let ahb = pending_frame.ahb as *mut c_void;
        if ahb.is_null() {
            continue;
        }

        let mut src = LsfgAhbImage::empty();
        let rc = ext::lsfg_ahb_import_image(
            wk.vk_instance,
            wk.vk_physical,
            wk.vk_device,
            ahb,
            &mut src,
        );
        if rc != 0 {
            log_w!("importAhbImage failed rc={}", rc);
            ext::AHardwareBuffer_release(ahb);
            continue;
        }

        let new_slot = if wk.presents_done % 2 == 0 { 0usize } else { 1usize };
        let prev_slot = 1 - new_slot;

        if wk.frames_copied < 30 {
            let lbl = format!("pre_copy_src[{}]", wk.frames_copied);
            sample_ahb_luma(src.ahb, &lbl);
        }

        let run_framegen = wk.framegen_ctx_id >= 0
            && !ATOMS.bypass.load(Ordering::Relaxed)
            && !ATOMS.framegen_auto_disabled.load(Ordering::Relaxed);
        // CPU reads of in_slot AHBs (anti-artifacts suppression / luma diag)
        // require the native copy queue to be idle before reading; otherwise
        // hand off completion via an exported semaphore fd instead of
        // queue_wait_idle. Bypass/passthrough has no framegen submit to wait on
        // the semaphore, so it uses the synchronous copy.
        let want_async_sem = run_framegen
            && !DIAG_LUMA
            && !ATOMS.anti_artifacts.load(Ordering::Relaxed)
            && wk.gpu_post == 0;
        let mut copy_sem_fd = -1;
        if wk.frames_copied == 0 {
            let slot0 = wk.in_slot[0];
            let slot1 = wk.in_slot[1];
            if process_real_frame_into_slot(&mut wk, &src, &slot0, false).is_none()
                || process_real_frame_into_slot(&mut wk, &src, &slot1, false).is_none()
            {
                log_w!("bootstrap frame input processing failed");
                destroy_ahb_image(&mut wk, &mut src);
                ext::AHardwareBuffer_release(ahb);
                continue;
            }
        } else {
            let slot_new = wk.in_slot[new_slot];
            let Some(fd) = process_real_frame_into_slot(&mut wk, &src, &slot_new, want_async_sem)
            else {
                log_w!("frame input processing failed");
                destroy_ahb_image(&mut wk, &mut src);
                ext::AHardwareBuffer_release(ahb);
                continue;
            };
            copy_sem_fd = fd;
        }

        if wk.frames_copied < 8 {
            if wk.frames_copied == 0 {
                let a0 = wk.in_slot[0].ahb;
                let a1 = wk.in_slot[1].ahb;
                sample_ahb_luma(a0, "post_copy slot0");
                sample_ahb_luma(a1, "post_copy slot1");
            } else {
                let lbl = format!("post_copy slot{}", new_slot);
                let a = wk.in_slot[new_slot].ahb;
                sample_ahb_luma(a, &lbl);
            }
        }

        wk.frames_copied += 1;
        let suppress_generated_frames = ATOMS.anti_artifacts.load(Ordering::Relaxed)
            && wk.frames_copied > 1
            && {
                let prev = wk.in_slot[prev_slot];
                let cur = wk.in_slot[new_slot];
                ext::lsfg_render_should_suppress(
                    prev.ahb,
                    prev.extent_width,
                    prev.extent_height,
                    cur.ahb,
                    cur.extent_width,
                    cur.extent_height,
                ) != 0
            };

        destroy_ahb_image(&mut wk, &mut src);
        ext::AHardwareBuffer_release(ahb);

        let t_copy_done = now_ns();

        if run_framegen {
            let out_sems: Vec<i32> = Vec::new();
            // in_slot[0]/in_slot[1] alternate as the newest capture. LSFG 4.0
            // shader contract (verified against SPIR-V and upstream
            // wrapper.cpp): layer `iteration % 2` holds the current frame and
            // layer `(iteration + 1) % 2` holds the previous frame. Since
            // new_slot flips in lockstep with presents_done (== context
            // iteration parity), the required mapping is constant:
            // layer 0 <- in_slot[0], layer 1 <- in_slot[1].
            let swap_inputs = false;
            let present_rc = ext::lsfg_4_0_present_context(
                wk.framegen_ctx_id,
                copy_sem_fd,
                if out_sems.is_empty() {
                    std::ptr::null()
                } else {
                    out_sems.as_ptr()
                },
                out_sems.len(),
                if swap_inputs { 1 } else { 0 },
            );
            if present_rc != 0 {
                let msg = last_error_string();
                let what = if msg.is_empty() {
                    "framegen error".to_string()
                } else {
                    msg
                };
                log_e!("presentContext threw: {}", what);
                let is_device_lost =
                    what.contains("error -4") || what.contains("DEVICE_LOST");
                if is_device_lost && !ATOMS.framegen_auto_disabled.load(Ordering::Relaxed) {
                    log_e!(
                        "presentContext: VK_ERROR_DEVICE_LOST — auto-disabling framegen for this session (passthrough until next context reinit)"
                    );
                    ATOMS
                        .framegen_auto_disabled
                        .store(true, Ordering::Relaxed);
                }
                continue;
            }
            let t_present_done = now_ns();

            ext::lsfg_4_0_wait_idle();
            let t_wait_idle_done = now_ns();

            if DIAG_LUMA && wk.frames_copied < 30 && !wk.outputs.is_empty() {
                for (i, o) in wk.outputs.iter().enumerate() {
                    let lbl = format!(
                        "gen_out{}[{}] iter={} swap={} new_slot={}",
                        i, wk.frames_copied, wk.presents_done, swap_inputs, new_slot
                    );
                    sample_ahb_luma(o.ahb, &lbl);
                }
            }

            let mut blit_work_ns_this_frame: i64 = 0;
            let capture_ts = pending_frame.capture_timestamp_ns;

            let mut timed_blit = |wk: &mut WorkerData, img: LsfgAhbImage| {
                let t0 = now_ns();
                unsafe { blit_output_to_window(wk, img, true); }
                let t1 = now_ns();
                blit_work_ns_this_frame += t1 - t0;
                if t1 > capture_ts {
                    prof.capture_to_display_ns += t1 - capture_ts;
                }
                prof.blit_count += 1;
            };

            let (shizuku_enabled, shizuku_ts, shizuku_frame_time, _shizuku_jitter) =
                load_shizuku_timing_sample();
            let have_shizuku_cadence = shizuku_enabled
                && shizuku_frame_time > 0
                && shizuku_ts >= capture_ts;
            let have_capture_delta = have_prev_capture_timestamp
                && capture_ts > prev_capture_timestamp_ns;
            let capture_interval_ns = compute_capture_interval_ns(
                &mut cadence,
                have_shizuku_cadence,
                have_capture_delta,
                capture_ts,
                prev_capture_timestamp_ns,
                shizuku_frame_time,
                ATOMS.outlier_ratio_micro.load(Ordering::Relaxed),
                ATOMS.ema_alpha_micro.load(Ordering::Relaxed),
                ATOMS.target_fps_cap_hz.load(Ordering::Relaxed),
                wk.multiplier + 1,
            );
            prev_capture_timestamp_ns = capture_ts;
            have_prev_capture_timestamp = capture_ts > 0;

            if suppress_generated_frames {
                let img = wk.in_slot[new_slot];
                timed_blit(&mut wk, img);
            } else if !wk.outputs.is_empty() && capture_interval_ns != 0 {
                let slot_count = wk.outputs.len() as i64 + 1;
                // Reserve time for the final blit so the whole cycle fits inside
                // the capture interval.
                let blit_reserve_ns = 3_000_000i64.min(capture_interval_ns / 4);
                let step = (capture_interval_ns - blit_reserve_ns) / slot_count;
                // Anchor output deadlines to the start of this frame's work:
                // copy + present + waitIdle already consume ~17ms of a ~33ms
                // capture interval. Anchoring to now_ns() afterwards adds a full
                // step on top, so wallEnd exceeds the source interval, the
                // queue backs up and posted FPS falls below multiplier * real.
                let mut deadline = frame_work_started_ns;
                let mut last_posted_at = frame_work_started_ns;
                for i in 0..wk.outputs.len() {
                    let o = wk.outputs[i];
                    deadline += step;
                    if step > 0 {
                        deadline = sleep_until_vsync_aligned(deadline, last_posted_at, step);
                    }
                    timed_blit(&mut wk, o);
                    last_posted_at = now_ns();
                }
                deadline += step;
                if step > 0 {
                    sleep_until_vsync_aligned(deadline, last_posted_at, step);
                }
                let real_img = wk.in_slot[new_slot];
                timed_blit(&mut wk, real_img);
            } else {
                for i in 0..wk.outputs.len() {
                    let o = wk.outputs[i];
                    timed_blit(&mut wk, o);
                }
                let real_img = wk.in_slot[new_slot];
                timed_blit(&mut wk, real_img);
            }

            if !suppress_generated_frames {
                ATOMS
                    .generated_frames
                    .fetch_add(wk.outputs.len() as u64, Ordering::Relaxed);
            }
            wk.presents_done += 1;

            let t_frame_end = now_ns();
            prof.copy_ns += t_copy_done - frame_work_started_ns;
            prof.present_ns += t_present_done - t_copy_done;
            prof.wait_idle_ns += t_wait_idle_done - t_present_done;
            prof.blit_ns += blit_work_ns_this_frame;
            prof.total_ns += t_frame_end - frame_work_started_ns;
            prof.samples += 1;
            if prof.samples >= PROFILE_WINDOW {
                let n = prof.samples as f64;
                let avg_wait_idle_ms = (prof.wait_idle_ns as f64 / n) / 1_000_000.0;
                let avg_wall_end_ms = (prof.total_ns as f64 / n) / 1_000_000.0;
                let avg_queue_ms = (prof.queue_ns as f64 / n) / 1_000_000.0;
                let avg_latency_ms = if prof.blit_count > 0 {
                    (prof.capture_to_display_ns as f64 / prof.blit_count as f64) / 1_000_000.0
                } else {
                    0.0
                };
                log_w!(
                    "frame profile (avg over {}): copy={:.2}ms present={:.2}ms waitIdle={:.2}ms blitWork={:.2}ms wallEnd={:.2}ms queue={:.2}ms latency={:.2}ms (totalMult={}x gen={})",
                    prof.samples,
                    (prof.copy_ns as f64 / n) / 1_000_000.0,
                    (prof.present_ns as f64 / n) / 1_000_000.0,
                    avg_wait_idle_ms,
                    (prof.blit_ns as f64 / n) / 1_000_000.0,
                    avg_wall_end_ms,
                    avg_queue_ms,
                    avg_latency_ms,
                    wk.multiplier + 1,
                    wk.multiplier
                );
                ATOMS
                    .profile_snapshot_copy_ns
                    .store(prof.copy_ns, Ordering::Relaxed);
                ATOMS
                    .profile_snapshot_present_ns
                    .store(prof.present_ns, Ordering::Relaxed);
                ATOMS
                    .profile_snapshot_wait_idle_ns
                    .store(prof.wait_idle_ns, Ordering::Relaxed);
                ATOMS
                    .profile_snapshot_blit_ns
                    .store(prof.blit_ns, Ordering::Relaxed);
                ATOMS
                    .profile_snapshot_total_ns
                    .store(prof.total_ns, Ordering::Relaxed);
                ATOMS
                    .profile_snapshot_queue_ns
                    .store(prof.queue_ns, Ordering::Relaxed);
                ATOMS
                    .profile_snapshot_latency_ns
                    .store(prof.capture_to_display_ns, Ordering::Relaxed);
                ATOMS
                    .profile_snapshot_blit_count
                    .store(prof.blit_count as i64, Ordering::Relaxed);
                ATOMS
                    .profile_snapshot_samples
                    .store(prof.samples as i64, Ordering::Relaxed);
                prof = ProfileAccum::default();
            }
        } else {
            let img = wk.in_slot[new_slot];
            blit_output_to_window(&mut wk, img, true);
        }
    }
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

unsafe fn cleanup_state(sh: &mut SharedInner, wk: &mut WorkerData) {
    for pf in sh.pending.drain(..) {
        if pf.ahb != 0 {
            ext::AHardwareBuffer_release(pf.ahb as *mut c_void);
        }
    }

    if wk.framegen_ctx_id >= 0 {
        let _ = ext::lsfg_4_0_delete_context(wk.framegen_ctx_id);
        wk.framegen_ctx_id = -1;
    }
    if wk.framegen_init_ok {
        ext::lsfg_4_0_finalize();
        wk.framegen_init_ok = false;
    }
    free_loader_ctx(wk);

    {
        let instance = wk.vk_instance;
        let device = wk.vk_device;
        for o in wk.outputs.iter_mut() {
            destroy_ahb_image_handles(instance, device, o);
        }
    }
    wk.outputs.clear();

    if wk.gpu_post != 0 {
        ext::lsfg_gpu_post_reset(
            wk.gpu_post as *mut c_void,
            wk.vk_instance,
            wk.vk_device,
        );
    }
    destroy_ahb_image_field(wk, DestroyTarget::GpuPostImage);
    destroy_ahb_image_field(wk, DestroyTarget::InSlot0);
    destroy_ahb_image_field(wk, DestroyTarget::InSlot1);

    if wk.npu_post != 0 {
        ext::lsfg_nnapi_post_reset(wk.npu_post as *mut c_void);
    }
    if wk.cpu_post != 0 {
        ext::lsfg_cpu_post_reset(wk.cpu_post as *mut c_void);
    }

    destroy_swapchain(sh);
    sh.swap_win_w = 0;
    sh.swap_win_h = 0;

    sh.vk = None;
    wk.vk_instance = 0;
    wk.vk_physical = 0;
    wk.vk_device = 0;
    wk.vk_queue = 0;
    wk.vk_family = 0;
    wk.vk_pool = 0;
    wk.device_uuid = 0;

    sh.initialized = false;
    ATOMS.generated_frames.store(0, Ordering::Relaxed);
    ATOMS.posted_frames.store(0, Ordering::Relaxed);
    ATOMS.unique_captures.store(0, Ordering::Relaxed);
    ATOMS.raw_captures.store(0, Ordering::Relaxed);
    {
        let mut ch = capture_hash();
        ch.last_hash = 0;
        ch.valid = false;
    }
    ATOMS.post_ring_head.store(0, Ordering::Relaxed);
    for slot in ATOMS.post_ring_timestamps.iter() {
        slot.store(0, Ordering::Relaxed);
    }
    ATOMS
        .shizuku_sample_timestamp_ns
        .store(0, Ordering::Relaxed);
    ATOMS.shizuku_frame_time_ns.store(0, Ordering::Relaxed);
    ATOMS
        .shizuku_pacing_jitter_ns
        .store(0, Ordering::Relaxed);
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_render_loop_init(
    cache_dir: *const c_char,
    cfg: *const LsfgRenderLoopConfig,
) -> i32 {
    if cfg.is_null() {
        return K_RENDER_LOOP_SESSION_FAILED;
    }
    let cfg = &*cfg;
    let mut sh = shared();
    if sh.initialized {
        return K_RENDER_LOOP_ALREADY_INIT;
    }
    let mut wk = worker();

    let total_mult = total_multiplier(cfg.multiplier);
    wk.multiplier = total_mult - 1;
    wk.performance_mode = cfg.performance != 0;
    wk.framegen_fp16 = cfg.framegen_fp16 != 0;
    wk.hdr = cfg.hdr != 0;
    ATOMS
        .anti_artifacts
        .store(cfg.anti_artifacts != 0, Ordering::Relaxed);

    let requested_npu = cfg.npu_post_processing != 0;
    wk.npu_preset = preset_in_range(cfg.npu_preset, 4);
    wk.npu_upscale_factor = if cfg.npu_upscale_factor == 2 { 2 } else { 1 };
    wk.npu_amount = clamp01(cfg.npu_amount);
    wk.npu_radius = if cfg.npu_radius < 0.5 {
        0.5
    } else if cfg.npu_radius > 2.0 {
        2.0
    } else {
        cfg.npu_radius
    };
    wk.npu_threshold = clamp01(cfg.npu_threshold);
    wk.npu_fp16 = cfg.npu_fp16 != 0;
    if requested_npu && wk.npu_preset == 0 && wk.npu_upscale_factor != 2 {
        wk.npu_preset = 1;
    }
    let npu_wants_work = wk.npu_preset != 0 || wk.npu_upscale_factor == 2;
    let npu_device_count = ext::lsfg_nnapi_accelerator_devices(std::ptr::null_mut(), 0);
    let npu_available = requested_npu && npu_wants_work && npu_device_count > 0;
    ATOMS
        .npu_post_processing
        .store(npu_available, Ordering::Relaxed);
    ATOMS
        .cpu_post_processing
        .store(cfg.cpu_post_processing != 0, Ordering::Relaxed);
    wk.cpu_preset = preset_in_range(cfg.cpu_preset, 6);
    wk.cpu_strength = clamp01(cfg.cpu_strength);
    wk.cpu_saturation = clamp01(cfg.cpu_saturation);
    wk.cpu_vibrance = clamp01(cfg.cpu_vibrance);
    wk.cpu_vignette = clamp01(cfg.cpu_vignette);
    wk.gpu_post_processing = cfg.gpu_post_processing != 0;
    wk.gpu_stage = if cfg.gpu_stage == 0 { 0 } else { 1 };
    wk.gpu_method = preset_in_range(cfg.gpu_method, 15);
    wk.gpu_upscale_factor = clamp_scale(cfg.gpu_upscale_factor);
    wk.gpu_sharpness = clamp01(cfg.gpu_sharpness);
    wk.gpu_strength = clamp01(cfg.gpu_strength);
    wk.gpu_noop_logged = false;
    if wk.gpu_post_processing {
        log_i!(
            "GPU post-processing configured: method={} stage={} scale={:.2} sharp={:.2} strength={:.2}",
            gpu_method_name_str(wk.gpu_method),
            gpu_stage_name_str(wk.gpu_stage),
            wk.gpu_upscale_factor,
            wk.gpu_sharpness,
            wk.gpu_strength
        );
    }
    if requested_npu && !npu_available {
        log_w!(
            "NPU post-processing requested but no dedicated NNAPI accelerator is available. NPU category disabled."
        );
    } else if npu_available {
        let len = ext::lsfg_nnapi_summary(std::ptr::null_mut(), 0);
        let mut buf = vec![0u8; len as usize + 1];
        if len > 0 {
            ext::lsfg_nnapi_summary(buf.as_mut_ptr() as *mut c_char, buf.len() as u32);
        }
        let summary = String::from_utf8_lossy(&buf[..len as usize]).into_owned();
        log_i!(
            "NPU post-processing enabled: preset={} upscale={}x amount={:.2} radius={:.2} fp16={} devices={}",
            wk.npu_preset,
            wk.npu_upscale_factor,
            wk.npu_amount,
            wk.npu_radius,
            wk.npu_fp16 as i32,
            summary
        );
    }
    if ATOMS.cpu_post_processing.load(Ordering::Relaxed) {
        log_i!(
            "CPU post-processing enabled: preset={} strength={:.2} sat={:.2} vibrance={:.2} vignette={:.2}",
            wk.cpu_preset,
            wk.cpu_strength,
            wk.cpu_saturation,
            wk.cpu_vibrance,
            wk.cpu_vignette
        );
    }

    // LSFG 4.0 (upstream lsfg-vk) uses flowScale directly in calculateMaxIters;
    // unlike the 3.1 path it must NOT be inverted to 1/user_flow.
    wk.flow_scale = cfg.flow_scale.clamp(0.25, 1.0);
    apply_pacing_params_impl(
        cfg.target_fps_cap,
        cfg.ema_alpha,
        cfg.outlier_ratio,
        cfg.vsync_slack_ms,
        cfg.queue_depth,
    );
    log_i!(
        "Pacing: cap={}Hz alpha={:.3} outlier={:.2} slack={:.1}ms queue={}",
        ATOMS.target_fps_cap_hz.load(Ordering::Relaxed),
        ATOMS.ema_alpha_micro.load(Ordering::Relaxed) as f64 / 1_000_000.0,
        ATOMS.outlier_ratio_micro.load(Ordering::Relaxed) as f64 / 1_000_000.0,
        ATOMS.vsync_slack_ns.load(Ordering::Relaxed) as f64 / 1_000_000.0,
        ATOMS.queue_depth.load(Ordering::Relaxed)
    );

    ATOMS.generated_frames.store(0, Ordering::Relaxed);
    ATOMS.posted_frames.store(0, Ordering::Relaxed);
    ATOMS.unique_captures.store(0, Ordering::Relaxed);
    ATOMS.raw_captures.store(0, Ordering::Relaxed);
    {
        let mut ch = capture_hash();
        ch.last_hash = 0;
        ch.valid = false;
    }
    ATOMS.post_ring_head.store(0, Ordering::Relaxed);
    for slot in ATOMS.post_ring_timestamps.iter() {
        slot.store(0, Ordering::Relaxed);
    }
    ATOMS.push_log_count.store(0, Ordering::Relaxed);
    ATOMS.blit_log_count.store(0, Ordering::Relaxed);
    sh.luma_gate_open = false;
    sh.luma_gate_dark_count = 0;
    sh.luma_gate_start_ns = 0;
    ATOMS
        .shizuku_sample_timestamp_ns
        .store(0, Ordering::Relaxed);
    ATOMS.shizuku_frame_time_ns.store(0, Ordering::Relaxed);
    ATOMS
        .shizuku_pacing_jitter_ns
        .store(0, Ordering::Relaxed);
    wk.frames_copied = 0;
    wk.presents_done = 0;
    ATOMS
        .framegen_auto_disabled
        .store(false, Ordering::Relaxed);
    wk.framegen_ctx_id = -1;
    wk.framegen_init_ok = false;

    if wk.npu_post == 0 {
        wk.npu_post = ext::lsfg_nnapi_post_create() as usize;
    }
    if wk.cpu_post == 0 {
        wk.cpu_post = ext::lsfg_cpu_post_create() as usize;
    }
    if wk.gpu_post == 0 {
        wk.gpu_post = ext::lsfg_gpu_post_create() as usize;
    }

    let session = match VkSession::create() {
        Ok(s) => s,
        Err(rc) => {
            log_e!("create_session failed rc={}", rc);
            return K_RENDER_LOOP_SESSION_FAILED;
        }
    };
    let has_surface_fns = {
        let inst_handle = session.instance.handle();
        let names: [&CStr; 5] = [
            c"vkCreateAndroidSurfaceKHR",
            c"vkDestroySurfaceKHR",
            c"vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
            c"vkGetPhysicalDeviceSurfaceFormatsKHR",
            c"vkGetPhysicalDeviceSurfaceSupportKHR",
        ];
        let mut all = true;
        for n in names {
            let p = session
                .entry
                .get_instance_proc_addr(inst_handle, n.as_ptr());
            if p.is_none() {
                all = false;
                break;
            }
        }
        if !all {
            log_w!("WSI surface functions unresolvable on this driver — disabling WSI");
        }
        all
    };
    let mut session = session;
    if !has_surface_fns {
        session.has_swapchain = false;
    }
    wk.vk_instance = session.instance.handle().as_raw();
    wk.vk_physical = session.physical_device.as_raw();
    wk.vk_device = session.device.handle().as_raw();
    wk.vk_queue = session.compute_queue.as_raw();
    wk.vk_family = session.compute_family_idx;
    wk.vk_pool = session.command_pool.as_raw();
    wk.device_uuid = session.device_uuid;
    sh.vk = Some(session);

    let render_w = if gpu_wants_pre_lsfg(&wk) {
        ((cfg.width as f32 * wk.gpu_upscale_factor).round().max(1.0)) as u32
    } else {
        cfg.width
    };
    let render_h = if gpu_wants_pre_lsfg(&wk) {
        ((cfg.height as f32 * wk.gpu_upscale_factor).round().max(1.0)) as u32
    } else {
        cfg.height
    };
    if gpu_wants_pre_lsfg(&wk) {
        log_i!(
            "GPU pre-LSFG active: capture={}x{} render={}x{} method={}",
            cfg.width,
            cfg.height,
            render_w,
            render_h,
            gpu_method_name_str(wk.gpu_method)
        );
    }

    let fmt = vk::Format::R8G8B8A8_UNORM.as_raw();
    for i in 0..2 {
        let rc = ext::lsfg_ahb_create_image(
            wk.vk_instance,
            wk.vk_physical,
            wk.vk_device,
            render_w,
            render_h,
            fmt,
            &mut wk.in_slot[i],
        );
        if rc != 0 {
            log_e!("createAhbImage(input {}) failed rc={}", i, rc);
            cleanup_state(&mut sh, &mut wk);
            log_i!("Render loop shut down");
            return K_RENDER_LOOP_BUFFER_ALLOC;
        }
        init_in_slot_image_layout(&wk, wk.in_slot[i].image);
    }

    let output_count = wk.multiplier.max(0) as usize;
    wk.outputs = Vec::with_capacity(output_count);
    for i in 0..output_count {
        let mut img = LsfgAhbImage::empty();
        let rc = ext::lsfg_ahb_create_image(
            wk.vk_instance,
            wk.vk_physical,
            wk.vk_device,
            render_w,
            render_h,
            fmt,
            &mut img,
        );
        if rc != 0 {
            log_e!("createAhbImage(output {}) failed rc={}", i, rc);
            cleanup_state(&mut sh, &mut wk);
            log_i!("Render loop shut down");
            return K_RENDER_LOOP_BUFFER_ALLOC;
        }
        wk.outputs.push(img);
    }

    wk.framegen_init_ok = init_framegen(&mut wk, cache_dir);
    if wk.framegen_init_ok {
        match create_framegen_context(&mut wk) {
            Some(id) => wk.framegen_ctx_id = id,
            None => {
                log_e!(
                    "createFramegenContext failed — running in capture-only mode (counter will stay at 0)"
                );
                wk.framegen_ctx_id = -1;
            }
        }
    } else {
        wk.framegen_ctx_id = -1;
    }

    sh.initialized = true;
    sh.stop_requested = false;
    ATOMS.output_stalled.store(false, Ordering::Relaxed);
    sh.worker = Some(std::thread::spawn(|| unsafe { worker_thread() }));

    log_w!(
        "Render loop initialised: capture={}x{} render={}x{} totalMult={}x (gen={} extra) flowScale={:.2} hdr={} perf={} npu={} cpu={} gpu={} ctxId={}",
        cfg.width,
        cfg.height,
        render_w,
        render_h,
        total_mult,
        wk.multiplier,
        wk.flow_scale,
        wk.hdr as i32,
        wk.performance_mode as i32,
        ATOMS.npu_post_processing.load(Ordering::Relaxed) as i32,
        ATOMS.cpu_post_processing.load(Ordering::Relaxed) as i32,
        wk.gpu_post_processing as i32,
        wk.framegen_ctx_id
    );

    if wk.framegen_ctx_id >= 0 {
        K_OK
    } else {
        K_RENDER_LOOP_FRAMEGEN_DISABLED
    }
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_render_loop_set_output_surface(
    win: *mut c_void,
    w: u32,
    h: u32,
) {
    let mut sh = shared();
    destroy_swapchain(&mut sh);
    if sh.out_window != 0 {
        ext::ANativeWindow_release(sh.out_window as *mut c_void);
        sh.out_window = 0;
    }
    if !win.is_null() {
        ext::ANativeWindow_acquire(win);
        sh.out_window = win as usize;
        sh.out_width = w;
        sh.out_height = h;
        sh.swap_win_w = w;
        sh.swap_win_h = h;
        sh.window_cpu_producer_locked = false;
        let cpu_post_active = ATOMS.npu_post_processing.load(Ordering::Relaxed)
            || ATOMS.cpu_post_processing.load(Ordering::Relaxed);
        if K_ENABLE_WSI_SWAPCHAIN && !cpu_post_active && sh.initialized {
            if create_swapchain(&mut sh) {
                log_w!(
                    "Output surface attached {}x{} native=0x{:x} path=WSI",
                    w,
                    h,
                    win as usize
                );
            } else {
                log_w!(
                    "Output surface attached {}x{} native=0x{:x} path=CPU (swapchain unavailable)",
                    w,
                    h,
                    win as usize
                );
            }
        } else {
            let why = if !K_ENABLE_WSI_SWAPCHAIN {
                "WSI disabled"
            } else if cpu_post_active {
                "post-process=on"
            } else if !sh.initialized {
                "pre-init"
            } else {
                "unknown"
            };
            log_w!(
                "Output surface attached {}x{} native=0x{:x} path=CPU ({})",
                w,
                h,
                win as usize,
                why
            );
        }
    } else {
        sh.out_width = 0;
        sh.out_height = 0;
        sh.swap_win_w = 0;
        sh.swap_win_h = 0;
        log_w!("Output surface detached");
    }
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_render_loop_push_frame(ahb: *mut c_void, timestamp_ns: i64) {
    if ahb.is_null() {
        return;
    }
    let push_log_index = ATOMS.push_log_count.load(Ordering::Relaxed);
    if push_log_index < 30 {
        let mut desc = AhbDesc::default();
        ext::AHardwareBuffer_describe(ahb, &mut desc);
        if ATOMS.push_log_count.fetch_add(1, Ordering::Relaxed) < 30 {
            log_w!(
                "pushFrame #{} ahb={}x{} stride={} fmt={} usage=0x{:x} ts={}",
                push_log_index + 1,
                desc.width,
                desc.height,
                desc.stride,
                desc.format,
                desc.usage,
                timestamp_ns
            );
        }
    }

    ATOMS.raw_captures.fetch_add(1, Ordering::Relaxed);
    let hash = ext::lsfg_render_capture_content_hash(ahb);
    if hash != 0 {
        let mut ch = capture_hash();
        if !ch.valid {
            ch.last_hash = hash;
            ch.valid = true;
            ATOMS.unique_captures.fetch_add(1, Ordering::Relaxed);
        } else if hash != ch.last_hash {
            ch.last_hash = hash;
            ATOMS.unique_captures.fetch_add(1, Ordering::Relaxed);
        } else {
            return;
        }
    }

    ext::AHardwareBuffer_acquire(ahb);
    {
        let mut sh = shared();
        if !sh.initialized {
            ext::AHardwareBuffer_release(ahb);
            return;
        }
        let max_pending = ATOMS.queue_depth.load(Ordering::Relaxed).max(0) as usize;
        if sh.pending.len() >= max_pending {
            if let Some(front) = sh.pending.pop_front() {
                if front.ahb != 0 {
                    ext::AHardwareBuffer_release(front.ahb as *mut c_void);
                }
            }
        }
        sh.pending.push_back(PendingFrame {
            ahb: ahb as usize,
            queued_at_ns: now_ns(),
            capture_timestamp_ns: timestamp_ns,
        });
    }
    PENDING_CV.notify_one();
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_render_loop_shutdown() {
    let handle = {
        let mut sh = shared();
        sh.stop_requested = true;
        PENDING_CV.notify_all();
        sh.worker.take()
    };
    if let Some(h) = handle {
        let _ = h.join();
    }
    {
        let mut sh = shared();
        let mut wk = worker();
        cleanup_state(&mut sh, &mut wk);
    }
    log_i!("Render loop shut down");
}

// ---------------------------------------------------------------------------
// Metrics getters / setters
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn lsfg_render_loop_get_generated_frame_count() -> u64 {
    ATOMS.generated_frames.load(Ordering::Relaxed)
}

#[no_mangle]
pub extern "C" fn lsfg_render_loop_get_posted_frame_count() -> u64 {
    ATOMS.posted_frames.load(Ordering::Relaxed)
}

#[no_mangle]
pub extern "C" fn lsfg_render_loop_get_unique_capture_count() -> u64 {
    ATOMS.unique_captures.load(Ordering::Relaxed)
}

#[no_mangle]
pub extern "C" fn lsfg_render_loop_get_raw_capture_count() -> u64 {
    ATOMS.raw_captures.load(Ordering::Relaxed)
}

#[no_mangle]
pub extern "C" fn lsfg_render_loop_is_output_stalled() -> i32 {
    ATOMS.output_stalled.load(Ordering::Relaxed) as i32
}

#[no_mangle]
pub extern "C" fn lsfg_render_loop_get_average_queue_ms() -> f64 {
    let samples = ATOMS.profile_snapshot_samples.load(Ordering::Relaxed);
    if samples <= 0 {
        return 0.0;
    }
    let queue_ns = ATOMS.profile_snapshot_queue_ns.load(Ordering::Relaxed);
    (queue_ns as f64 / samples as f64) / 1_000_000.0
}

#[no_mangle]
pub extern "C" fn lsfg_render_loop_get_average_latency_ms() -> f64 {
    let blit_count = ATOMS.profile_snapshot_blit_count.load(Ordering::Relaxed);
    if blit_count <= 0 {
        return 0.0;
    }
    let latency_ns = ATOMS.profile_snapshot_latency_ns.load(Ordering::Relaxed);
    (latency_ns as f64 / blit_count as f64) / 1_000_000.0
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_render_loop_get_profile_window_ns(
    out: *mut i64,
    cap: u32,
) -> u32 {
    if out.is_null() || cap < 6 {
        return 0;
    }
    let samples = ATOMS.profile_snapshot_samples.load(Ordering::Relaxed);
    if samples <= 0 {
        return 0;
    }
    *out.add(0) = ATOMS.profile_snapshot_copy_ns.load(Ordering::Relaxed);
    *out.add(1) = ATOMS.profile_snapshot_present_ns.load(Ordering::Relaxed);
    *out.add(2) = ATOMS.profile_snapshot_wait_idle_ns.load(Ordering::Relaxed);
    *out.add(3) = ATOMS.profile_snapshot_blit_ns.load(Ordering::Relaxed);
    *out.add(4) = ATOMS.profile_snapshot_total_ns.load(Ordering::Relaxed);
    *out.add(5) = samples;
    6
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_render_loop_get_recent_post_intervals_ns(
    out_intervals_ns: *mut i64,
    cap: u32,
) -> u32 {
    if out_intervals_ns.is_null() || cap == 0 {
        return 0;
    }
    let head = ATOMS.post_ring_head.load(Ordering::Acquire);
    if head < 2 {
        return 0;
    }
    let mut ring = [0u64; K_POST_RING_SIZE];
    for i in 0..K_POST_RING_SIZE {
        ring[i] = ATOMS.post_ring_timestamps[i].load(Ordering::Relaxed);
    }
    let out = std::slice::from_raw_parts_mut(out_intervals_ns, cap as usize);
    collect_post_intervals(head, &ring, out)
}

#[no_mangle]
pub extern "C" fn lsfg_render_loop_set_bypass(bypass: i32) {
    ATOMS.bypass.store(bypass != 0, Ordering::Relaxed);
}

#[no_mangle]
pub extern "C" fn lsfg_render_loop_set_anti_artifacts(enabled: i32) {
    ATOMS.anti_artifacts.store(enabled != 0, Ordering::Relaxed);
}

#[no_mangle]
pub extern "C" fn lsfg_render_loop_set_vsync_period_ns(period_ns: i64) {
    let v = if period_ns < 0 { 0 } else { period_ns };
    ATOMS.vsync_period_ns.store(v, Ordering::Relaxed);
}

#[no_mangle]
pub extern "C" fn lsfg_render_loop_set_pacing_params(
    target_fps_cap: i32,
    ema_alpha: f32,
    outlier_ratio: f32,
    vsync_slack_ms: f32,
    queue_depth: i32,
) {
    apply_pacing_params_impl(
        target_fps_cap,
        ema_alpha,
        outlier_ratio,
        vsync_slack_ms,
        queue_depth,
    );
}

#[no_mangle]
pub extern "C" fn lsfg_render_loop_set_shizuku_timing_enabled(enabled: i32) {
    let en = enabled != 0;
    ATOMS.shizuku_timing_enabled.store(en, Ordering::Relaxed);
    if !en {
        ATOMS
            .shizuku_sample_timestamp_ns
            .store(0, Ordering::Relaxed);
        ATOMS.shizuku_frame_time_ns.store(0, Ordering::Relaxed);
        ATOMS
            .shizuku_pacing_jitter_ns
            .store(0, Ordering::Relaxed);
    }
    log_i!("Shizuku timing {}", if en { "enabled" } else { "disabled" });
}

#[no_mangle]
pub extern "C" fn lsfg_render_loop_report_shizuku_timing(
    timestamp_ns: i64,
    frame_time_ns: i64,
    pacing_jitter_ns: i64,
) {
    if !ATOMS.shizuku_timing_enabled.load(Ordering::Relaxed) {
        return;
    }
    ATOMS
        .shizuku_sample_timestamp_ns
        .store(timestamp_ns, Ordering::Relaxed);
    ATOMS
        .shizuku_frame_time_ns
        .store(frame_time_ns, Ordering::Relaxed);
    ATOMS.shizuku_pacing_jitter_ns.store(
        if pacing_jitter_ns >= 0 {
            pacing_jitter_ns
        } else {
            0
        },
        Ordering::Relaxed,
    );
}

// ---------------------------------------------------------------------------
// Host-side pure logic tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_clamps_and_flow_scale() {
        assert_eq!(clamp01(-1.0), 0.0);
        assert_eq!(clamp01(0.25), 0.25);
        assert_eq!(clamp01(2.0), 1.0);
        assert_eq!(clamp_scale(0.5), 1.0);
        assert_eq!(clamp_scale(1.5), 1.5);
        assert_eq!(clamp_scale(3.0), 2.0);
        assert_eq!(total_multiplier(0), 2);
        assert_eq!(total_multiplier(1), 2);
        assert_eq!(total_multiplier(4), 4);
        assert_eq!(preset_in_range(-1, 4), 0);
        assert_eq!(preset_in_range(3, 4), 3);
        assert_eq!(preset_in_range(9, 4), 0);
    }

    #[test]
    fn capture_interval_ema_and_cap() {
        let mut c = CaptureCadence::new();
        // First sample initializes EMA at 16ms.
        assert_eq!(
            compute_capture_interval_ns(&mut c, false, true, 16_000_000, 0, 0, 4_000_000, 125_000, 0, 3),
            16_000_000
        );
        // Second normal sample: EMA moves toward 20ms -> raw clamped to 2x EMA? no, 20ms < 32ms.
        let v = compute_capture_interval_ns(
            &mut c, false, true, 36_000_000, 16_000_000, 0, 4_000_000, 125_000, 0, 3,
        );
        assert_eq!(v, 20_000_000);
        // Spike (500ms) is an outlier, EMA unchanged -> clamped to 2*16.5ms.
        let v = compute_capture_interval_ns(
            &mut c, false, true, 536_000_000, 36_000_000, 0, 4_000_000, 125_000, 0, 3,
        );
        assert!(v <= 34_000_000 && v >= 32_000_000);
        // FPS cap: 60fps total with 3 frames per pair -> floor 50ms.
        let mut c2 = CaptureCadence::new();
        let v = compute_capture_interval_ns(
            &mut c2, false, true, 10_000_000, 0, 0, 4_000_000, 125_000, 60, 3,
        );
        assert_eq!(v, 50_000_000);
        // Fallback when no timestamps: 16ms.
        let mut c3 = CaptureCadence::new();
        assert_eq!(
            compute_capture_interval_ns(&mut c3, false, false, 0, 0, 0, 4_000_000, 125_000, 0, 3),
            16_000_000
        );
        assert_eq!(
            compute_capture_interval_ns(&mut c3, false, false, 100, 0, 0, 4_000_000, 125_000, 0, 3),
            0
        );
    }

    #[test]
    fn capture_interval_dropped_gaps_do_not_inflate_ema() {
        let mut c = CaptureCadence::new();
        // Establish 30fps source cadence (33.3ms).
        assert_eq!(
            compute_capture_interval_ns(&mut c, false, true, 33_333_333, 0, 0, 3_000_000, 200_000, 0, 2),
            33_333_333
        );
        // A dropped capture produces a 2x gap; EMA must stay near 33.3ms.
        for k in 1..=5 {
            let ts = 33_333_333 + k * 66_666_666;
            let prev = ts - 66_666_666;
            let v = compute_capture_interval_ns(
                &mut c, false, true, ts, prev, 0, 3_000_000, 200_000, 0, 2,
            );
            assert!((v - 33_333_333).abs() < 2_000_000, "gap {k} produced {v}");
        }
        assert!((c.ema_ns - 33_333_333.0).abs() < 2_000_000.0);
        // Sustained 2x gaps eventually mean the source really slowed down.
        let mut ts = 33_333_333;
        for _ in 0..8 {
            let prev = ts;
            ts += 66_666_666;
            compute_capture_interval_ns(
                &mut c, false, true, ts, prev, 0, 3_000_000, 200_000, 0, 2,
            );
        }
        assert!(c.ema_ns > 55_000_000.0, "sustained slowdown ignored: {}", c.ema_ns);
    }

    #[test]
    fn post_ring_intervals_newest_first() {
        let mut ring = [0u64; K_POST_RING_SIZE];
        ring[0] = 1000;
        ring[1] = 2000;
        ring[2] = 3500;
        let mut out = [0i64; 8];
        let n = collect_post_intervals(3, &ring, &mut out);
        assert_eq!(n, 2);
        assert_eq!(out[0], 1500);
        assert_eq!(out[1], 1000);

        // Wraparound: head=130 means newest slot (129 % 128) = 1.
        let mut ring2 = [0u64; K_POST_RING_SIZE];
        ring2[0] = 100;
        ring2[1] = 500;
        let mut out2 = [0i64; 8];
        let n = collect_post_intervals(130, &ring2, &mut out2);
        assert_eq!(n, 1);
        assert_eq!(out2[0], 400);

        // Fewer than 2 entries.
        assert_eq!(collect_post_intervals(1, &ring, &mut out), 0);
        // Zero gap stops.
        let mut ring3 = [0u64; K_POST_RING_SIZE];
        ring3[0] = 0;
        ring3[1] = 100;
        ring3[2] = 200;
        let n = collect_post_intervals(3, &ring3, &mut out);
        assert_eq!(n, 1);
        assert_eq!(out[0], 100);
    }
}
