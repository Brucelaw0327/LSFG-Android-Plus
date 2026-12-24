//! JNI entry points for com.lsfg.android.session.NativeBridge.
//!
//! Rust port of LSFG-Android-Application/app/src/main/cpp/lsfg_jni.cpp.
//! Uses a minimal hand-written JNI FFI (function-table indices verified against
//! the NDK's jni.h) so no external jni crate is required offline.

use std::ffi::{c_char, c_void, CStr};
use std::ptr;

use crate::render_loop::{
    lsfg_render_loop_get_average_latency_ms, lsfg_render_loop_get_average_queue_ms,
    lsfg_render_loop_get_generated_frame_count, lsfg_render_loop_get_posted_frame_count,
    lsfg_render_loop_get_profile_window_ns, lsfg_render_loop_get_recent_post_intervals_ns,
    lsfg_render_loop_get_raw_capture_count, lsfg_render_loop_get_unique_capture_count,
    lsfg_render_loop_init,
    lsfg_render_loop_is_output_stalled, lsfg_render_loop_push_frame,
    lsfg_render_loop_report_shizuku_timing, lsfg_render_loop_set_anti_artifacts,
    lsfg_render_loop_set_bypass, lsfg_render_loop_set_output_surface,
    lsfg_render_loop_set_pacing_params, lsfg_render_loop_set_shizuku_timing_enabled,
    lsfg_render_loop_set_vsync_period_ns, lsfg_render_loop_shutdown, LsfgRenderLoopConfig,
};

// JNI primitive/object types (arm64-v8a).
type JBoolean = u8;
type JInt = i32;
type JLong = i64;
type JFloat = f32;
type JDouble = f64;
type JObject = *mut c_void;
type JString = *mut c_void;
type JArray = *mut c_void;
type JLongArray = *mut c_void;

const JNI_TRUE: JBoolean = 1;
const JNI_FALSE: JBoolean = 0;

const K_ERR_DLL_UNREADABLE: i32 = -1;
const K_ERR_MISSING_RESOURCE: i32 = -2;

/// C++ ABI JNIEnv: the passed pointer points to a struct whose first member is
/// the JNINativeInterface function table pointer.
#[repr(C)]
pub struct JNIEnv {
    functions: *const *const c_void,
}

// JNINativeInterface_ indices from the NDK jni.h.
const IDX_NEW_STRING_UTF: usize = 167;
const IDX_GET_STRING_UTF_CHARS: usize = 169;
const IDX_RELEASE_STRING_UTF_CHARS: usize = 170;
const IDX_GET_ARRAY_LENGTH: usize = 171;
const IDX_GET_LONG_ARRAY_ELEMENTS: usize = 188;
const IDX_RELEASE_LONG_ARRAY_ELEMENTS: usize = 196;

type NewStringUtfFn = unsafe extern "system" fn(*mut JNIEnv, *const c_char) -> JString;
type GetStringUtfCharsFn =
    unsafe extern "system" fn(*mut JNIEnv, JString, *mut u8) -> *const c_char;
type ReleaseStringUtfCharsFn = unsafe extern "system" fn(*mut JNIEnv, JString, *const c_char);
type GetArrayLengthFn = unsafe extern "system" fn(*mut JNIEnv, JArray) -> i32;
type GetLongArrayElementsFn = unsafe extern "system" fn(*mut JNIEnv, JLongArray, *mut u8) -> *mut i64;
type ReleaseLongArrayElementsFn = unsafe extern "system" fn(*mut JNIEnv, JLongArray, *mut i64, i32);

unsafe fn jni_func<T: Copy>(env: *mut JNIEnv, idx: usize) -> T {
    let table = (*env).functions;
    std::mem::transmute_copy(&*table.add(idx))
}

unsafe fn new_string_utf(env: *mut JNIEnv, bytes: *const c_char) -> JString {
    let f: NewStringUtfFn = jni_func(env, IDX_NEW_STRING_UTF);
    f(env, bytes)
}

unsafe fn get_string_utf_chars(env: *mut JNIEnv, s: JString) -> *const c_char {
    let f: GetStringUtfCharsFn = jni_func(env, IDX_GET_STRING_UTF_CHARS);
    f(env, s, ptr::null_mut())
}

unsafe fn release_string_utf_chars(env: *mut JNIEnv, s: JString, chars: *const c_char) {
    let f: ReleaseStringUtfCharsFn = jni_func(env, IDX_RELEASE_STRING_UTF_CHARS);
    f(env, s, chars);
}

unsafe fn get_array_length(env: *mut JNIEnv, arr: JArray) -> i32 {
    let f: GetArrayLengthFn = jni_func(env, IDX_GET_ARRAY_LENGTH);
    f(env, arr)
}

unsafe fn get_long_array_elements(env: *mut JNIEnv, arr: JLongArray) -> *mut i64 {
    let f: GetLongArrayElementsFn = jni_func(env, IDX_GET_LONG_ARRAY_ELEMENTS);
    f(env, arr, ptr::null_mut())
}

unsafe fn release_long_array_elements(env: *mut JNIEnv, arr: JLongArray, elems: *mut i64) {
    let f: ReleaseLongArrayElementsFn = jni_func(env, IDX_RELEASE_LONG_ARRAY_ELEMENTS);
    f(env, arr, elems, 0);
}

/// Mirrors jstring_to_std(): null jstring -> empty bytes; otherwise copies the
/// modified-UTF-8 bytes up to NUL and releases the JNI chars.
unsafe fn jstring_bytes(env: *mut JNIEnv, s: JString) -> Vec<u8> {
    if s.is_null() {
        return Vec::new();
    }
    let chars = get_string_utf_chars(env, s);
    if chars.is_null() {
        return Vec::new();
    }
    let bytes = CStr::from_ptr(chars).to_bytes().to_vec();
    release_string_utf_chars(env, s, chars);
    bytes
}

/// Returns a NUL-terminated copy of the jstring bytes (always at least one
/// byte so the returned pointer is a valid empty C string).
unsafe fn jstring_cstring(env: *mut JNIEnv, s: JString) -> Vec<u8> {
    let mut v = jstring_bytes(env, s);
    v.push(0);
    v
}

#[cfg(target_os = "android")]
mod sys {
    use super::{JNIEnv, JObject};
    use std::ffi::{c_char, c_void};

    extern "C" {
        pub fn lsfg_shader_extract_dll_to_spirv(
            dll_path: *const c_char,
            cache_dir: *const c_char,
        ) -> i32;
        pub fn lsfg_shader_load_spirv_by_name(
            cache_dir: *const c_char,
            name: *const c_char,
            out_len: *mut usize,
        ) -> *mut u8;
        pub fn lsfg_shader_free(ptr: *mut u8, len: usize);
        pub fn lsfg_shader_fp16_available(cache_dir: *const c_char) -> bool;

        pub fn lsfg_vk_probe_shaders(cache_dir: *const c_char) -> i32;
        pub fn lsfg_vk_device_supports_float16() -> i32;

        pub fn lsfg_nnapi_has_npu() -> i32;
        pub fn lsfg_nnapi_summary(out: *mut c_char, cap: u32) -> u32;

        pub fn lsfg_log_init_crash_reporter(
            crash_path: *const c_char,
            log_path: *const c_char,
        );

        pub fn ANativeWindow_fromSurface(env: *mut JNIEnv, surface: JObject) -> *mut c_void;
        pub fn ANativeWindow_release(window: *mut c_void);
        pub fn AHardwareBuffer_fromHardwareBuffer(
            env: *mut JNIEnv,
            hardware_buffer: JObject,
        ) -> *mut c_void;
    }
}

#[cfg(not(target_os = "android"))]
mod sys {
    use super::{JNIEnv, JObject};
    use std::ffi::{c_char, c_void};

    pub unsafe fn lsfg_shader_extract_dll_to_spirv(
        _dll_path: *const c_char,
        _cache_dir: *const c_char,
    ) -> i32 {
        -1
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
    pub unsafe fn lsfg_shader_fp16_available(_cache_dir: *const c_char) -> bool {
        false
    }
    pub unsafe fn lsfg_vk_probe_shaders(_cache_dir: *const c_char) -> i32 {
        -11
    }
    pub unsafe fn lsfg_vk_device_supports_float16() -> i32 {
        0
    }
    pub unsafe fn lsfg_nnapi_has_npu() -> i32 {
        0
    }
    pub unsafe fn lsfg_nnapi_summary(_out: *mut c_char, _cap: u32) -> u32 {
        0
    }
    pub unsafe fn lsfg_log_init_crash_reporter(
        _crash_path: *const c_char,
        _log_path: *const c_char,
    ) {
    }
    pub unsafe fn ANativeWindow_fromSurface(_env: *mut JNIEnv, _surface: JObject) -> *mut c_void {
        std::ptr::null_mut()
    }
    pub unsafe fn ANativeWindow_release(_window: *mut c_void) {}
    pub unsafe fn AHardwareBuffer_fromHardwareBuffer(
        _env: *mut JNIEnv,
        _hardware_buffer: JObject,
    ) -> *mut c_void {
        std::ptr::null_mut()
    }
}

const VERSION: &[u8] = b"lsfg-android 0.1.2\0";

#[no_mangle]
pub unsafe extern "system" fn Java_com_lsfg_android_session_NativeBridge_nativeVersion(
    env: *mut JNIEnv,
    _thiz: JObject,
) -> JString {
    new_string_utf(env, VERSION.as_ptr() as *const c_char)
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_lsfg_android_session_NativeBridge_initCrashReporter(
    env: *mut JNIEnv,
    _thiz: JObject,
    crash_path: JString,
    log_path: JString,
) {
    let crash = jstring_cstring(env, crash_path);
    let log = jstring_cstring(env, log_path);
    sys::lsfg_log_init_crash_reporter(
        crash.as_ptr() as *const c_char,
        log.as_ptr() as *const c_char,
    );
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_lsfg_android_session_NativeBridge_extractShaders(
    env: *mut JNIEnv,
    _thiz: JObject,
    dll_path: JString,
    _dll_sha256: JString,
    cache_dir: JString,
) -> JInt {
    let path = jstring_bytes(env, dll_path);
    let cache = jstring_bytes(env, cache_dir);
    if path.is_empty() || cache.is_empty() {
        return K_ERR_DLL_UNREADABLE;
    }
    let mut path = path;
    let mut cache = cache;
    path.push(0);
    cache.push(0);
    sys::lsfg_shader_extract_dll_to_spirv(
        path.as_ptr() as *const c_char,
        cache.as_ptr() as *const c_char,
    )
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_lsfg_android_session_NativeBridge_probeShaders(
    env: *mut JNIEnv,
    _thiz: JObject,
    cache_dir: JString,
) -> JInt {
    let cache = jstring_cstring(env, cache_dir);
    let dir = match std::ffi::CStr::from_bytes_until_nul(&cache) {
        Ok(s) => std::path::PathBuf::from(s.to_string_lossy().into_owned()),
        Err(_) => return -11,
    };
    // LSFG 4.0 cache: 55 full-precision <name>.spv + 49 half/<name>.spv.
    let mut full = 0usize;
    let mut half = 0usize;
    for (subdir, count) in [(None, &mut full), (Some("half"), &mut half)] {
        let path = match subdir {
            Some(s) => dir.join(s),
            None => dir.clone(),
        };
        let Ok(entries) = std::fs::read_dir(path) else {
            return -11;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("spv") {
                continue;
            }
            let Ok(bytes) = std::fs::read(&p) else {
                return -11;
            };
            if bytes.len() < 20 || &bytes[..4] != [0x03, 0x02, 0x23, 0x07] {
                return -12;
            }
            *count += 1;
        }
    }
    if full < 55 || half < 49 {
        -11
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_lsfg_android_session_NativeBridge_initContext(
    env: *mut JNIEnv,
    _thiz: JObject,
    cache_dir: JString,
    width: JInt,
    height: JInt,
    multiplier: JInt,
    flow_scale: JFloat,
    performance: JBoolean,
    hdr: JBoolean,
    anti_artifacts: JBoolean,
    framegen_fp16: JBoolean,
    npu_post_processing: JBoolean,
    npu_preset: JInt,
    npu_upscale_factor: JInt,
    npu_amount: JFloat,
    npu_radius: JFloat,
    npu_threshold: JFloat,
    npu_fp16: JBoolean,
    cpu_post_processing: JBoolean,
    cpu_preset: JInt,
    cpu_strength: JFloat,
    cpu_saturation: JFloat,
    cpu_vibrance: JFloat,
    cpu_vignette: JFloat,
    gpu_post_processing: JBoolean,
    gpu_stage: JInt,
    gpu_method: JInt,
    gpu_upscale_factor: JFloat,
    gpu_sharpness: JFloat,
    gpu_strength: JFloat,
    target_fps_cap: JInt,
    ema_alpha: JFloat,
    outlier_ratio: JFloat,
    vsync_slack_ms: JFloat,
    queue_depth: JInt,
) -> JInt {
    let mut cache = jstring_bytes(env, cache_dir);
    if cache.is_empty() || width <= 0 || height <= 0 {
        return K_ERR_DLL_UNREADABLE;
    }
    cache.push(0);
    let cache_ptr = cache.as_ptr() as *const c_char;

    // Sanity check: at least one cached SPIR-V file must exist.
    let mut probe_len = 0usize;
    let probe = sys::lsfg_shader_load_spirv_by_name(
        cache_ptr,
        b"lsfg4.0-mipmaps1\0".as_ptr() as *const c_char,
        &mut probe_len,
    );
    if probe.is_null() || probe_len == 0 {
        if !probe.is_null() {
            sys::lsfg_shader_free(probe, probe_len);
        }
        return K_ERR_MISSING_RESOURCE;
    }
    sys::lsfg_shader_free(probe, probe_len);

    let cfg = LsfgRenderLoopConfig {
        width: width as u32,
        height: height as u32,
        multiplier,
        flow_scale,
        performance: (performance == JNI_TRUE) as u8,
        hdr: (hdr == JNI_TRUE) as u8,
        anti_artifacts: (anti_artifacts == JNI_TRUE) as u8,
        framegen_fp16: (framegen_fp16 == JNI_TRUE) as u8,
        npu_post_processing: (npu_post_processing == JNI_TRUE) as u8,
        npu_preset,
        npu_upscale_factor,
        npu_amount,
        npu_radius,
        npu_threshold,
        npu_fp16: (npu_fp16 == JNI_TRUE) as u8,
        cpu_post_processing: (cpu_post_processing == JNI_TRUE) as u8,
        cpu_preset,
        cpu_strength,
        cpu_saturation,
        cpu_vibrance,
        cpu_vignette,
        gpu_post_processing: (gpu_post_processing == JNI_TRUE) as u8,
        gpu_stage,
        gpu_method,
        gpu_upscale_factor,
        gpu_sharpness,
        gpu_strength,
        target_fps_cap,
        ema_alpha,
        outlier_ratio,
        vsync_slack_ms,
        queue_depth,
    };
    lsfg_render_loop_init(cache_ptr, &cfg)
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_lsfg_android_session_NativeBridge_isNpuAvailable(
    _env: *mut JNIEnv,
    _thiz: JObject,
) -> JBoolean {
    if sys::lsfg_nnapi_has_npu() != 0 {
        JNI_TRUE
    } else {
        JNI_FALSE
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_lsfg_android_session_NativeBridge_isFramegenFp16Supported(
    env: *mut JNIEnv,
    _thiz: JObject,
    cache_dir: JString,
) -> JBoolean {
    if sys::lsfg_vk_device_supports_float16() == 0 {
        return JNI_FALSE;
    }
    if cache_dir.is_null() {
        return JNI_FALSE;
    }
    let cache = jstring_bytes(env, cache_dir);
    if cache.is_empty() {
        return JNI_FALSE;
    }
    let mut cache = cache;
    cache.push(0);
    if sys::lsfg_shader_fp16_available(cache.as_ptr() as *const c_char) {
        JNI_TRUE
    } else {
        JNI_FALSE
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_lsfg_android_session_NativeBridge_getNpuSummary(
    env: *mut JNIEnv,
    _thiz: JObject,
) -> JString {
    let len = sys::lsfg_nnapi_summary(ptr::null_mut(), 0) as usize;
    let mut buf = vec![0u8; len + 1];
    sys::lsfg_nnapi_summary(buf.as_mut_ptr() as *mut c_char, buf.len() as u32);
    buf[len] = 0;
    new_string_utf(env, buf.as_ptr() as *const c_char)
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_lsfg_android_session_NativeBridge_setOutputSurface(
    env: *mut JNIEnv,
    _thiz: JObject,
    surface: JObject,
    w: JInt,
    h: JInt,
) {
    let win = if !surface.is_null() {
        sys::ANativeWindow_fromSurface(env, surface)
    } else {
        ptr::null_mut()
    };
    lsfg_render_loop_set_output_surface(win, w as u32, h as u32);
    if !win.is_null() {
        // setOutputSurface has acquired its own reference; release ours.
        sys::ANativeWindow_release(win);
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_lsfg_android_session_NativeBridge_pushFrame(
    env: *mut JNIEnv,
    _thiz: JObject,
    hardware_buffer: JObject,
    timestamp_ns: JLong,
) {
    if hardware_buffer.is_null() {
        return;
    }
    let ahb = sys::AHardwareBuffer_fromHardwareBuffer(env, hardware_buffer);
    lsfg_render_loop_push_frame(ahb, timestamp_ns as i64);
}

#[no_mangle]
pub extern "system" fn Java_com_lsfg_android_session_NativeBridge_getGeneratedFrameCount(
    _env: *mut JNIEnv,
    _thiz: JObject,
) -> JLong {
    lsfg_render_loop_get_generated_frame_count() as JLong
}

#[no_mangle]
pub extern "system" fn Java_com_lsfg_android_session_NativeBridge_getPostedFrameCount(
    _env: *mut JNIEnv,
    _thiz: JObject,
) -> JLong {
    lsfg_render_loop_get_posted_frame_count() as JLong
}

#[no_mangle]
pub extern "system" fn Java_com_lsfg_android_session_NativeBridge_getUniqueCaptureCount(
    _env: *mut JNIEnv,
    _thiz: JObject,
) -> JLong {
    lsfg_render_loop_get_unique_capture_count() as JLong
}

#[no_mangle]
pub extern "system" fn Java_com_lsfg_android_session_NativeBridge_getRawCaptureCount(
    _env: *mut JNIEnv,
    _thiz: JObject,
) -> JLong {
    lsfg_render_loop_get_raw_capture_count() as JLong
}

#[no_mangle]
pub extern "system" fn Java_com_lsfg_android_session_NativeBridge_isOutputStalled(
    _env: *mut JNIEnv,
    _thiz: JObject,
) -> JBoolean {
    if lsfg_render_loop_is_output_stalled() != 0 {
        JNI_TRUE
    } else {
        JNI_FALSE
    }
}

#[no_mangle]
pub extern "system" fn Java_com_lsfg_android_session_NativeBridge_getAverageQueueMs(
    _env: *mut JNIEnv,
    _thiz: JObject,
) -> JDouble {
    lsfg_render_loop_get_average_queue_ms() as f64
}

#[no_mangle]
pub extern "system" fn Java_com_lsfg_android_session_NativeBridge_getAverageLatencyMs(
    _env: *mut JNIEnv,
    _thiz: JObject,
) -> JDouble {
    lsfg_render_loop_get_average_latency_ms() as f64
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_lsfg_android_session_NativeBridge_getRecentPostIntervalsNs(
    env: *mut JNIEnv,
    _thiz: JObject,
    out_array: JLongArray,
) -> JInt {
    if out_array.is_null() {
        return 0;
    }
    let cap = get_array_length(env, out_array);
    if cap <= 0 {
        return 0;
    }
    let buf = get_long_array_elements(env, out_array);
    if buf.is_null() {
        return 0;
    }
    let written = lsfg_render_loop_get_recent_post_intervals_ns(buf, cap as u32);
    release_long_array_elements(env, out_array, buf);
    written as i32
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_lsfg_android_session_NativeBridge_getProfileWindowNs(
    env: *mut JNIEnv,
    _thiz: JObject,
    out_array: JLongArray,
) -> JInt {
    if out_array.is_null() {
        return 0;
    }
    let cap = get_array_length(env, out_array);
    if cap < 6 {
        return 0;
    }
    let buf = get_long_array_elements(env, out_array);
    if buf.is_null() {
        return 0;
    }
    let written = lsfg_render_loop_get_profile_window_ns(buf, cap as u32);
    release_long_array_elements(env, out_array, buf);
    written as i32
}

#[no_mangle]
pub extern "system" fn Java_com_lsfg_android_session_NativeBridge_setBypass(
    _env: *mut JNIEnv,
    _thiz: JObject,
    bypass: JBoolean,
) {
    lsfg_render_loop_set_bypass((bypass == JNI_TRUE) as i32);
}

#[no_mangle]
pub extern "system" fn Java_com_lsfg_android_session_NativeBridge_setAntiArtifacts(
    _env: *mut JNIEnv,
    _thiz: JObject,
    enabled: JBoolean,
) {
    lsfg_render_loop_set_anti_artifacts((enabled == JNI_TRUE) as i32);
}

#[no_mangle]
pub extern "system" fn Java_com_lsfg_android_session_NativeBridge_setVsyncPeriodNs(
    _env: *mut JNIEnv,
    _thiz: JObject,
    period_ns: JLong,
) {
    lsfg_render_loop_set_vsync_period_ns(period_ns as i64);
}

#[no_mangle]
pub extern "system" fn Java_com_lsfg_android_session_NativeBridge_setPacingParams(
    _env: *mut JNIEnv,
    _thiz: JObject,
    target_fps_cap: JInt,
    ema_alpha: JFloat,
    outlier_ratio: JFloat,
    vsync_slack_ms: JFloat,
    queue_depth: JInt,
) {
    lsfg_render_loop_set_pacing_params(
        target_fps_cap,
        ema_alpha,
        outlier_ratio,
        vsync_slack_ms,
        queue_depth,
    );
}

#[no_mangle]
pub extern "system" fn Java_com_lsfg_android_session_NativeBridge_setShizukuTimingEnabled(
    _env: *mut JNIEnv,
    _thiz: JObject,
    enabled: JBoolean,
) {
    lsfg_render_loop_set_shizuku_timing_enabled((enabled == JNI_TRUE) as i32);
}

#[no_mangle]
pub extern "system" fn Java_com_lsfg_android_session_NativeBridge_reportShizukuTiming(
    _env: *mut JNIEnv,
    _thiz: JObject,
    timestamp_ns: JLong,
    frame_time_ns: JLong,
    pacing_jitter_ns: JLong,
) {
    lsfg_render_loop_report_shizuku_timing(timestamp_ns as i64, frame_time_ns as i64, pacing_jitter_ns as i64);
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_lsfg_android_session_NativeBridge_destroyContext(
    _env: *mut JNIEnv,
    _thiz: JObject,
) {
    lsfg_render_loop_shutdown();
}

const _: () = {
    // Ensure the function pointer helpers are considered used on all targets.
    let _ = (IDX_NEW_STRING_UTF, IDX_GET_STRING_UTF_CHARS, IDX_RELEASE_STRING_UTF_CHARS);
    let _ = (IDX_GET_ARRAY_LENGTH, IDX_GET_LONG_ARRAY_ELEMENTS, IDX_RELEASE_LONG_ARRAY_ELEMENTS);
};
