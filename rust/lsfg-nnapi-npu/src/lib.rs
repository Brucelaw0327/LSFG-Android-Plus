//! Rust port of LSFG-Android-Application/app/src/main/cpp/nnapi_npu.cpp.
//!
//! NNAPI accelerator device enumeration and summary strings. On non-Android
//! hosts the platform query returns no devices so the pure logic can be tested.

use std::ffi::{c_char, c_void};

pub const DEVICE_UNKNOWN: i32 = 0;
pub const DEVICE_OTHER: i32 = 1;
pub const DEVICE_CPU: i32 = 2;
pub const DEVICE_GPU: i32 = 3;
pub const DEVICE_ACCELERATOR: i32 = 4;

const REJECT_NAMES: &[&str] = &[
    "cpu",
    "gpu",
    "reference",
    "nnapi-reference",
    "google-edgetpu-placeholder",
];

const NPU_BACKENDS: &[&str] = &[
    "npu", "dsp", "hexagon", "hta", "htp", "qti", "snpe", "apu", "neuron",
    "mediatek", "mtk", "eden", "exynos", "samsung", "kirin", "hiai",
    "ascend", "vsi", "vip", "ethos", "ane", "tpu",
];

const QUALCOMM_SOC_MARKERS: &[&str] = &[
    "qualcomm", "qcom", "snapdragon", "sm8", "sm8750", "sm8850", "pineapple",
    "sun", "kalama", "taro", "lahaina", "kona",
];

#[derive(Clone)]
struct DeviceInfo {
    handle: *mut c_void,
    name: String,
    device_type: i32,
    feature_level: i64,
}

fn lower(value: &str) -> String {
    value.to_ascii_lowercase()
}

fn contains_any(value: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| value.contains(n))
}

fn is_dedicated_nnapi_accelerator(device_type: i32, raw_name: &str) -> bool {
    if device_type == DEVICE_ACCELERATOR {
        return true;
    }
    if device_type == DEVICE_CPU || device_type == DEVICE_GPU {
        return false;
    }
    let name = lower(raw_name);
    if contains_any(&name, REJECT_NAMES) {
        return false;
    }
    device_type == DEVICE_OTHER && contains_any(&name, NPU_BACKENDS)
}

fn device_type_name(device_type: i32) -> &'static str {
    match device_type {
        DEVICE_OTHER => "other",
        DEVICE_CPU => "cpu",
        DEVICE_GPU => "gpu",
        DEVICE_ACCELERATOR => "accelerator",
        _ => "unknown",
    }
}

#[cfg(target_os = "android")]
mod platform {
    use super::DeviceInfo;
    use std::ffi::{c_char, c_void, CStr, CString};

    extern "C" {
        fn ANeuralNetworks_getDeviceCount(numDevices: *mut u32) -> i32;
        fn ANeuralNetworks_getDevice(devIndex: u32, device: *mut *mut c_void) -> i32;
        fn ANeuralNetworksDevice_getName(
            device: *const c_void,
            name: *mut *const c_char,
        ) -> i32;
        fn ANeuralNetworksDevice_getType(device: *const c_void, ty: *mut i32) -> i32;
        fn ANeuralNetworksDevice_getFeatureLevel(device: *const c_void, level: *mut i64) -> i32;
        fn __system_property_get(name: *const c_char, value: *mut c_char) -> i32;
    }

    pub fn get_device_count() -> Result<u32, i32> {
        let mut count = 0u32;
        let rc = unsafe { ANeuralNetworks_getDeviceCount(&mut count) };
        if rc != 0 {
            Err(rc)
        } else {
            Ok(count)
        }
    }

    pub fn get_device(index: u32) -> Option<DeviceInfo> {
        let mut handle: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { ANeuralNetworks_getDevice(index, &mut handle) };
        if rc != 0 || handle.is_null() {
            return None;
        }
        let mut name_ptr: *const c_char = std::ptr::null();
        unsafe { ANeuralNetworksDevice_getName(handle, &mut name_ptr) };
        let name = if name_ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(name_ptr) }
                .to_string_lossy()
                .into_owned()
        };
        let mut device_type = 0i32;
        unsafe { ANeuralNetworksDevice_getType(handle, &mut device_type) };
        let mut feature_level = 0i64;
        unsafe { ANeuralNetworksDevice_getFeatureLevel(handle, &mut feature_level) };
        Some(DeviceInfo {
            handle,
            name,
            device_type,
            feature_level,
        })
    }

    pub fn get_property(key: &str) -> String {
        let ckey = match CString::new(key) {
            Ok(k) => k,
            Err(_) => return String::new(),
        };
        let mut buf = [0u8; 128];
        let len = unsafe {
            __system_property_get(ckey.as_ptr(), buf.as_mut_ptr() as *mut c_char)
        };
        if len > 0 {
            let len = (len as usize).min(buf.len());
            String::from_utf8_lossy(&buf[..len]).into_owned()
        } else {
            String::new()
        }
    }
}

#[cfg(not(target_os = "android"))]
mod platform {
    use super::DeviceInfo;

    pub fn get_device_count() -> Result<u32, i32> {
        Ok(0)
    }

    pub fn get_device(_index: u32) -> Option<DeviceInfo> {
        None
    }

    pub fn get_property(_key: &str) -> String {
        String::new()
    }
}

fn android_property(key: &str) -> String {
    platform::get_property(key)
}

fn soc_fingerprint() -> String {
    let parts = [
        android_property("ro.soc.manufacturer"),
        android_property("ro.soc.model"),
        android_property("ro.hardware"),
        android_property("ro.board.platform"),
        android_property("ro.product.board"),
        android_property("ro.boot.hardware"),
    ];
    lower(&parts.join(" "))
}

fn has_snapdragon_npu_by_soc() -> bool {
    let soc = soc_fingerprint();
    contains_any(&soc, QUALCOMM_SOC_MARKERS)
}

fn accelerator_devices() -> Vec<DeviceInfo> {
    let Ok(count) = platform::get_device_count() else {
        return Vec::new();
    };
    let mut devices = Vec::new();
    for i in 0..count {
        let Some(info) = platform::get_device(i) else {
            continue;
        };
        if is_dedicated_nnapi_accelerator(info.device_type, &info.name) {
            devices.push(info);
        }
    }
    devices
}

pub fn nnapi_has_npu_accelerator() -> bool {
    if !accelerator_devices().is_empty() {
        return true;
    }
    has_snapdragon_npu_by_soc()
}

pub fn nnapi_accelerator_device_handles() -> Vec<*mut c_void> {
    accelerator_devices().into_iter().map(|d| d.handle).collect()
}

pub fn nnapi_npu_summary() -> String {
    let count = match platform::get_device_count() {
        Ok(c) => c,
        Err(_) => return "NNAPI device query failed".to_string(),
    };
    if count == 0 {
        let soc = soc_fingerprint();
        return if has_snapdragon_npu_by_soc() {
            format!(
                "No NNAPI devices reported; Snapdragon/Qualcomm SoC fallback matched: {}",
                soc
            )
        } else {
            format!("No NNAPI devices reported; SoC: {}", soc)
        };
    }

    let mut out = String::new();
    let mut wrote_any = false;
    for i in 0..count {
        let Some(info) = platform::get_device(i) else {
            continue;
        };
        if wrote_any {
            out.push_str("; ");
        }
        wrote_any = true;
        out.push_str(if info.name.is_empty() {
            "unnamed"
        } else {
            &info.name
        });
        out.push_str(" (");
        out.push_str(device_type_name(info.device_type));
        out.push_str(", featureLevel=");
        out.push_str(&info.feature_level.to_string());
        out.push(')');
    }

    let devices = if wrote_any {
        out
    } else {
        "No readable NNAPI devices".to_string()
    };
    let soc = soc_fingerprint();
    if has_snapdragon_npu_by_soc() {
        format!(
            "{}; Snapdragon/Qualcomm SoC fallback matched: {}",
            devices, soc
        )
    } else {
        format!("{}; SoC: {}", devices, soc)
    }
}

// ---------------------------------------------------------------------------
// C ABI for the C++ bridge (nnapi_npu.cpp).
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn lsfg_nnapi_has_npu() -> i32 {
    nnapi_has_npu_accelerator() as i32
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_nnapi_accelerator_devices(
    out: *mut *mut c_void,
    cap: u32,
) -> u32 {
    let handles = nnapi_accelerator_device_handles();
    if !out.is_null() && cap > 0 {
        let n = handles.len().min(cap as usize);
        for i in 0..n {
            *out.add(i) = handles[i];
        }
    }
    handles.len() as u32
}

/// Writes summary UTF-8 (NUL-terminated) into out if provided. Returns the
/// full length excluding the NUL terminator.
#[no_mangle]
pub unsafe extern "C" fn lsfg_nnapi_summary(out: *mut c_char, cap: u32) -> u32 {
    let s = nnapi_npu_summary();
    let bytes = s.as_bytes();
    if !out.is_null() && cap > 0 {
        let n = bytes.len().min(cap as usize - 1);
        std::ptr::copy_nonoverlapping(bytes.as_ptr() as *const c_char, out, n);
        *out.add(n) = 0;
    }
    bytes.len() as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifier_rules() {
        assert!(is_dedicated_nnapi_accelerator(DEVICE_ACCELERATOR, "anything"));
        assert!(!is_dedicated_nnapi_accelerator(DEVICE_CPU, "qti-npu"));
        assert!(!is_dedicated_nnapi_accelerator(DEVICE_GPU, "qti-npu"));
        assert!(is_dedicated_nnapi_accelerator(DEVICE_OTHER, "QTI-NPU"));
        assert!(is_dedicated_nnapi_accelerator(DEVICE_OTHER, "Hexagon DSP"));
        assert!(!is_dedicated_nnapi_accelerator(DEVICE_OTHER, "npu-reference"));
        assert!(!is_dedicated_nnapi_accelerator(DEVICE_OTHER, "unknown-device"));
    }

    #[test]
    fn soc_markers() {
        for s in ["qualcomm", "sm8750", "qcom sun", "pineapple"] {
            assert!(contains_any(s, QUALCOMM_SOC_MARKERS));
        }
        assert!(!contains_any("exynos 2400", QUALCOMM_SOC_MARKERS));
    }
}