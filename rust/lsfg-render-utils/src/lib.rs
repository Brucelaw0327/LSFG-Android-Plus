//! Incremental Rust port of helper functions from
//! LSFG-Android-Application/app/src/main/cpp/lsfg_render_loop.cpp:
//! pacing parameter clamping, AHB capture content hash and generated-frame
//! suppression heuristic.

use std::ffi::c_void;

const AHB_FORMAT_R8G8B8A8_UNORM: u32 = 1;
const AHB_FORMAT_R8G8B8X8_UNORM: u32 = 2;
const AHB_USAGE_CPU_READ_OFTEN: u64 = 3;
const AHB_USAGE_CPU_READ_RARELY: u64 = 2;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct AhbDesc {
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub format: u32,
    pub usage: u64,
    pub stride: u32,
    pub rfu0: u32,
    pub rfu1: u64,
}

#[cfg(target_os = "android")]
mod ahb_ffi {
    use super::AhbDesc;
    use std::ffi::c_void;

    extern "C" {
        pub fn AHardwareBuffer_describe(buffer: *const c_void, desc: *mut AhbDesc);
        pub fn AHardwareBuffer_lock(
            buffer: *mut c_void,
            usage: u64,
            fence: i32,
            rect: *const c_void,
            out: *mut *mut c_void,
        ) -> i32;
        pub fn AHardwareBuffer_unlock(buffer: *mut c_void, fence: *mut i32) -> i32;
    }
}

#[cfg(target_os = "android")]
fn ahb_describe(ahb: *mut c_void) -> AhbDesc {
    let mut desc = AhbDesc::default();
    unsafe { ahb_ffi::AHardwareBuffer_describe(ahb, &mut desc) };
    desc
}

#[cfg(not(target_os = "android"))]
fn ahb_describe(_ahb: *mut c_void) -> AhbDesc {
    AhbDesc::default()
}

#[cfg(target_os = "android")]
fn ahb_lock(ahb: *mut c_void, usage: u64) -> Option<*mut c_void> {
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { ahb_ffi::AHardwareBuffer_lock(ahb, usage, -1, std::ptr::null(), &mut ptr) };
    if rc != 0 || ptr.is_null() {
        None
    } else {
        Some(ptr)
    }
}

#[cfg(not(target_os = "android"))]
fn ahb_lock(_ahb: *mut c_void, _usage: u64) -> Option<*mut c_void> {
    None
}

#[cfg(target_os = "android")]
fn ahb_unlock(ahb: *mut c_void) {
    unsafe {
        ahb_ffi::AHardwareBuffer_unlock(ahb, std::ptr::null_mut());
    }
}

#[cfg(not(target_os = "android"))]
fn ahb_unlock(_ahb: *mut c_void) {}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppliedPacing {
    pub target_fps_cap: i32,
    pub ema_alpha_micro: i64,
    pub outlier_ratio_micro: i64,
    pub vsync_slack_ns: i64,
    pub queue_depth: i32,
}

pub fn apply_pacing_params(
    mut target_fps_cap: i32,
    mut ema_alpha: f32,
    mut outlier_ratio: f32,
    mut vsync_slack_ms: f32,
    mut queue_depth: i32,
) -> AppliedPacing {
    if target_fps_cap < 0 {
        target_fps_cap = 0;
    }
    if target_fps_cap > 0 && target_fps_cap < 15 {
        target_fps_cap = 15;
    }
    if target_fps_cap > 240 {
        target_fps_cap = 240;
    }
    if ema_alpha < 0.05 || ema_alpha > 0.5 || !ema_alpha.is_finite() {
        ema_alpha = 0.125;
    }
    if outlier_ratio < 2.0 || outlier_ratio > 8.0 || !outlier_ratio.is_finite() {
        outlier_ratio = 4.0;
    }
    if vsync_slack_ms < 1.0 || vsync_slack_ms > 5.0 || !vsync_slack_ms.is_finite() {
        vsync_slack_ms = 2.0;
    }
    if queue_depth < 2 {
        queue_depth = 2;
    }
    if queue_depth > 6 {
        queue_depth = 6;
    }
    AppliedPacing {
        target_fps_cap,
        ema_alpha_micro: (ema_alpha as f64 * 1_000_000.0) as i64,
        outlier_ratio_micro: (outlier_ratio as f64 * 1_000_000.0) as i64,
        vsync_slack_ns: (vsync_slack_ms as f64 * 1_000_000.0) as i64,
        queue_depth,
    }
}

/// FNV-1a hash of a 32x18 RGB grid sampled from an AHB. Returns 0 on failure;
/// a genuine hash of 0 is mapped to 1 to preserve the 0 sentinel.
///
/// An 8x8 luma grid was too coarse: small but distinct game-frame changes (HUD,
/// characters, effects) often missed all 64 sample points, so "real fps" was
/// undercounted by 2-4x relative to the game's actual render rate.
pub fn capture_content_hash(ahb: *mut c_void) -> u32 {
    if ahb.is_null() {
        return 0;
    }
    let desc = ahb_describe(ahb);
    if desc.format != AHB_FORMAT_R8G8B8A8_UNORM && desc.format != AHB_FORMAT_R8G8B8X8_UNORM {
        return 0;
    }
    let Some(ptr) = ahb_lock(ahb, AHB_USAGE_CPU_READ_OFTEN) else {
        return 0;
    };
    let bytes = ptr as *const u8;
    let stride = desc.stride * 4u32;
    const GRID_X: u32 = 32;
    const GRID_Y: u32 = 18;
    let max_x = desc.width.saturating_sub(1);
    let max_y = desc.height.saturating_sub(1);
    let mut hash: u32 = 0x811c_9dc5;
    unsafe {
        for gy in 0..GRID_Y {
            let y = ((gy * desc.height) / GRID_Y).min(max_y);
            for gx in 0..GRID_X {
                let x = ((gx * desc.width) / GRID_X).min(max_x);
                let p = bytes.add((y * stride + x * 4u32) as usize);
                for c in 0..3 {
                    hash = (hash ^ *p.add(c) as u32).wrapping_mul(0x0100_0193);
                }
            }
        }
    }
    ahb_unlock(ahb);
    if hash == 0 {
        1
    } else {
        hash
    }
}

pub fn should_suppress_generated_frames(
    prev_ahb: *mut c_void,
    prev_w: u32,
    prev_h: u32,
    cur_ahb: *mut c_void,
    cur_w: u32,
    cur_h: u32,
) -> bool {
    if prev_ahb.is_null() || cur_ahb.is_null() {
        return false;
    }
    if prev_w == 0 || prev_h == 0 {
        return false;
    }
    if prev_w != cur_w || prev_h != cur_h {
        return true;
    }
    let prev_desc = ahb_describe(prev_ahb);
    let cur_desc = ahb_describe(cur_ahb);
    if prev_desc.format != AHB_FORMAT_R8G8B8A8_UNORM || cur_desc.format != AHB_FORMAT_R8G8B8A8_UNORM {
        return false;
    }
    let Some(prev_ptr) = ahb_lock(prev_ahb, AHB_USAGE_CPU_READ_RARELY) else {
        return false;
    };
    let Some(cur_ptr) = ahb_lock(cur_ahb, AHB_USAGE_CPU_READ_RARELY) else {
        ahb_unlock(prev_ahb);
        return false;
    };

    const GRID_X: u32 = 32;
    const GRID_Y: u32 = 18;
    const LUMA_DELTA_THRESHOLD: u64 = 26;
    let w = prev_desc.width.min(cur_desc.width);
    let h = prev_desc.height.min(cur_desc.height);
    let prev_stride = prev_desc.stride * 4;
    let cur_stride = cur_desc.stride * 4;
    let prev_bytes = prev_ptr as *const u8;
    let cur_bytes = cur_ptr as *const u8;
    let mut total_delta: u64 = 0;
    let mut samples: u32 = 0;
    unsafe {
        for gy in 0..GRID_Y {
            let y = ((gy * h) / GRID_Y).min(h - 1);
            for gx in 0..GRID_X {
                let x = ((gx * w) / GRID_X).min(w - 1);
                let a = prev_bytes.add((y * prev_stride + x * 4) as usize);
                let b = cur_bytes.add((y * cur_stride + x * 4) as usize);
                let prev_luma = (77 * *a as i32 + 150 * *a.add(1) as i32 + 29 * *a.add(2) as i32) >> 8;
                let cur_luma = (77 * *b as i32 + 150 * *b.add(1) as i32 + 29 * *b.add(2) as i32) >> 8;
                total_delta += (cur_luma - prev_luma).unsigned_abs() as u64;
                samples += 1;
            }
        }
    }
    ahb_unlock(cur_ahb);
    ahb_unlock(prev_ahb);
    samples > 0 && (total_delta / samples as u64) >= LUMA_DELTA_THRESHOLD
}

// C ABI ----------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn lsfg_render_apply_pacing(
    target_fps_cap: i32,
    ema_alpha: f32,
    outlier_ratio: f32,
    vsync_slack_ms: f32,
    queue_depth: i32,
) -> AppliedPacing {
    apply_pacing_params(target_fps_cap, ema_alpha, outlier_ratio, vsync_slack_ms, queue_depth)
}

#[no_mangle]
pub extern "C" fn lsfg_render_capture_content_hash(ahb: *mut c_void) -> u32 {
    capture_content_hash(ahb)
}

#[no_mangle]
pub extern "C" fn lsfg_render_should_suppress(
    prev_ahb: *mut c_void,
    prev_w: u32,
    prev_h: u32,
    cur_ahb: *mut c_void,
    cur_w: u32,
    cur_h: u32,
) -> i32 {
    should_suppress_generated_frames(prev_ahb, prev_w, prev_h, cur_ahb, cur_w, cur_h) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pacing_clamps() {
        let p = apply_pacing_params(-5, 0.01, 99.0, 0.0, 0);
        assert_eq!(p.target_fps_cap, 0);
        assert_eq!(p.ema_alpha_micro, 125_000);
        assert_eq!(p.outlier_ratio_micro, 4_000_000);
        assert_eq!(p.vsync_slack_ns, 2_000_000);
        assert_eq!(p.queue_depth, 2);

        let p = apply_pacing_params(10, 0.25, 5.0, 3.0, 10);
        assert_eq!(p.target_fps_cap, 15);
        assert_eq!(p.ema_alpha_micro, 250_000);
        assert_eq!(p.outlier_ratio_micro, 5_000_000);
        assert_eq!(p.vsync_slack_ns, 3_000_000);
        assert_eq!(p.queue_depth, 6);

        let p = apply_pacing_params(300, f32::NAN, f32::NAN, f32::NAN, 4);
        assert_eq!(p.target_fps_cap, 240);
        assert_eq!(p.ema_alpha_micro, 125_000);
        assert_eq!(p.outlier_ratio_micro, 4_000_000);
        assert_eq!(p.vsync_slack_ns, 2_000_000);
        assert_eq!(p.queue_depth, 4);
    }
}
// ---------------------------------------------------------------------------
// Additional render-loop helpers: AHardwareBuffer_getId, GPU method names,
// and vsync-aligned sleep.
// ---------------------------------------------------------------------------

use std::ffi::{c_char, c_int};
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

static GET_ID_ATTEMPTED: AtomicBool = AtomicBool::new(false);
static GET_ID_FN: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

type PfnAhbGetId = unsafe extern "C" fn(*const c_void, *mut u64) -> c_int;

#[cfg(target_os = "android")]
fn resolve_ahb_get_id() -> Option<PfnAhbGetId> {
    if !GET_ID_ATTEMPTED.swap(true, Ordering::SeqCst) {
        let lib = unsafe { libc::dlopen(c"libandroid.so".as_ptr(), libc::RTLD_NOW) };
        if !lib.is_null() {
            let sym = unsafe { libc::dlsym(lib, c"AHardwareBuffer_getId".as_ptr()) };
            if !sym.is_null() {
                GET_ID_FN.store(sym, Ordering::SeqCst);
            }
        }
    }
    let ptr = GET_ID_FN.load(Ordering::SeqCst);
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute::<*mut c_void, PfnAhbGetId>(ptr) })
    }
}

#[cfg(not(target_os = "android"))]
fn resolve_ahb_get_id() -> Option<PfnAhbGetId> {
    None
}

pub fn get_ahb_id(ahb: *mut c_void) -> u64 {
    if let Some(f) = resolve_ahb_get_id() {
        let mut id: u64 = 0;
        let rc = unsafe { f(ahb, &mut id) };
        if rc == 0 {
            return id;
        }
    }
    ahb as usize as u64
}

pub fn gpu_method_name(method: i32) -> *const c_char {
    let s: &'static [u8] = match method {
        0 => b"FSR1_EASU_RCAS\0",
        1 => b"AMD_CAS\0",
        2 => b"NVIDIA_NIS\0",
        3 => b"LANCZOS\0",
        4 => b"BICUBIC\0",
        5 => b"BILINEAR\0",
        6 => b"CATMULL_ROM\0",
        7 => b"MITCHELL_NETRAVALI\0",
        8 => b"ANIME4K_ULTRAFAST\0",
        9 => b"ANIME4K_RESTORE\0",
        10 => b"XBRZ\0",
        11 => b"EDGE_DIRECTED\0",
        12 => b"UNSHARP_MASK\0",
        13 => b"LUMA_SHARPEN\0",
        14 => b"CONTRAST_ADAPTIVE\0",
        15 => b"DEBAND\0",
        _ => b"FSR1_EASU_RCAS\0",
    };
    s.as_ptr() as *const c_char
}

pub fn gpu_stage_name(stage: i32) -> *const c_char {
    if stage == 0 {
        b"before_lsfg\0".as_ptr() as *const c_char
    } else {
        b"after_lsfg\0".as_ptr() as *const c_char
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sleep_until_vsync_aligned(
    now_ns: i64,
    mut deadline_ns: i64,
    last_posted_ns: i64,
    slot_budget_ns: i64,
    period_ns: i64,
    slack_ns: i64,
) -> i64 {
    if period_ns > 0 {
        let min_separated_slot = period_ns - slack_ns;
        if slot_budget_ns >= min_separated_slot {
            let earliest = last_posted_ns + period_ns - slack_ns;
            if deadline_ns < earliest {
                deadline_ns = earliest;
            }
        }
    }
    let sleep_ns = deadline_ns.saturating_sub(now_ns);
    if sleep_ns > 0 {
        let mut req = libc::timespec {
            tv_sec: (sleep_ns / 1_000_000_000) as libc::time_t,
            tv_nsec: (sleep_ns % 1_000_000_000) as libc::c_long,
        };
        loop {
            let mut rem: libc::timespec = unsafe { std::mem::zeroed() };
            let rc = unsafe { libc::nanosleep(&req, &mut rem) };
            if rc == 0 {
                break;
            }
            if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                req = rem;
                if req.tv_sec == 0 && req.tv_nsec == 0 {
                    break;
                }
            } else {
                break;
            }
        }
    }
    deadline_ns
}

#[no_mangle]
pub extern "C" fn lsfg_render_get_ahb_id(ahb: *mut c_void) -> u64 {
    get_ahb_id(ahb)
}

#[no_mangle]
pub extern "C" fn lsfg_render_gpu_method_name(method: i32) -> *const c_char {
    gpu_method_name(method)
}

#[no_mangle]
pub extern "C" fn lsfg_render_gpu_stage_name(stage: i32) -> *const c_char {
    gpu_stage_name(stage)
}

#[no_mangle]
pub extern "C" fn lsfg_render_sleep_until_vsync(
    now_ns: i64,
    deadline_ns: i64,
    last_posted_ns: i64,
    slot_budget_ns: i64,
    period_ns: i64,
    slack_ns: i64,
) -> i64 {
    sleep_until_vsync_aligned(
        now_ns,
        deadline_ns,
        last_posted_ns,
        slot_budget_ns,
        period_ns,
        slack_ns,
    )
}

#[cfg(test)]
mod more_tests {
    use super::*;

    #[test]
    fn names_match() {
        unsafe {
            assert_eq!(std::ffi::CStr::from_ptr(gpu_method_name(0)).to_str().unwrap(), "FSR1_EASU_RCAS");
            assert_eq!(std::ffi::CStr::from_ptr(gpu_method_name(15)).to_str().unwrap(), "DEBAND");
            assert_eq!(std::ffi::CStr::from_ptr(gpu_method_name(99)).to_str().unwrap(), "FSR1_EASU_RCAS");
            assert_eq!(std::ffi::CStr::from_ptr(gpu_stage_name(0)).to_str().unwrap(), "before_lsfg");
            assert_eq!(std::ffi::CStr::from_ptr(gpu_stage_name(3)).to_str().unwrap(), "after_lsfg");
        }
    }

    #[test]
    fn fallback_ahb_id_is_pointer() {
        let p = 0x1234usize as *mut c_void;
        assert_eq!(get_ahb_id(p), 0x1234);
    }
}