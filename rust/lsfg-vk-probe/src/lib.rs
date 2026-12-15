//! Rust port of LSFG-Android-Application/app/src/main/cpp/android_vk_probe.cpp.
//!
//! Headless Vulkan probes: SPIR-V cache validation, shaderFloat16 support,
//! and vulkanMemoryModel support.

use std::ffi::{c_char, CStr};

use ash::vk;

// DXBC resource range (255..302). Kept local so this crate does not pull in
// lsfg-shader's C ABI exports (which would duplicate symbols when both
// staticlibs are linked into liblsfg-android.so).
const RESOURCE_IDS: std::ops::RangeInclusive<u32> = 255..=302;

fn load_cached_spirv(cache_dir: &str, res_id: u32) -> Vec<u8> {
    let path = format!("{cache_dir}/{res_id}.spv");
    match std::fs::read(path) {
        Ok(mut data) => {
            if data.len() >= 20 {
                let ver = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
                if ver > 0x0001_0300 {
                    data[4..8].copy_from_slice(&0x0001_0300u32.to_le_bytes());
                }
            }
            data
        }
        Err(_) => Vec::new(),
    }
}

pub const K_OK: i32 = 0;
pub const K_PROBE_NO_VULKAN: i32 = -10;
pub const K_PROBE_MISSING_SPIRV: i32 = -11;
pub const K_PROBE_DRIVER_REJECTED: i32 = -12;

fn app_info(api_version: u32) -> vk::ApplicationInfo<'static> {
    vk::ApplicationInfo {
        p_application_name: c"lsfg-android".as_ptr(),
        application_version: vk::make_api_version(0, 0, 1, 0),
        p_engine_name: c"lsfg-vk".as_ptr(),
        engine_version: vk::make_api_version(0, 1, 0, 0),
        api_version,
        ..Default::default()
    }
}

struct HeadlessVk {
    _entry: ash::Entry,
    instance: ash::Instance,
}

unsafe fn create_instance(entry: ash::Entry, api_version: u32) -> Option<HeadlessVk> {
    let info = app_info(api_version);
    let create_info = vk::InstanceCreateInfo {
        p_application_info: &info,
        ..Default::default()
    };
    let instance = unsafe { entry.create_instance(&create_info, None) }.ok()?;
    Some(HeadlessVk { _entry: entry, instance })
}

fn create_probe_instance(api_version: u32) -> Option<HeadlessVk> {
    let entry = unsafe { ash::Entry::load() }.ok()?;
    unsafe { create_instance(entry, api_version) }
}

struct ProbeDevice {
    vk: HeadlessVk,
    device: ash::Device,
}

impl Drop for ProbeDevice {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_device(None);
            self.vk.instance.destroy_instance(None);
        }
    }
}

fn create_instance_and_device() -> Option<ProbeDevice> {
    let vk = create_probe_instance(vk::API_VERSION_1_1)?;
    let phys = unsafe { vk.instance.enumerate_physical_devices() }.ok()?;
    if phys.is_empty() {
        unsafe { vk.instance.destroy_instance(None) };
        return None;
    }
    let physical_device = phys[0];
    let queue_families =
        unsafe { vk.instance.get_physical_device_queue_family_properties(physical_device) };
    let mut compute_family = None;
    for (i, family) in queue_families.iter().enumerate() {
        if family.queue_flags.contains(vk::QueueFlags::COMPUTE) {
            compute_family = Some(i as u32);
            break;
        }
    }
    let Some(compute_family) = compute_family else {
        unsafe { vk.instance.destroy_instance(None) };
        return None;
    };
    let priority = 1.0f32;
    let queue_info = vk::DeviceQueueCreateInfo {
        queue_family_index: compute_family,
        queue_count: 1,
        p_queue_priorities: &priority,
        ..Default::default()
    };
    let device_info = vk::DeviceCreateInfo {
        queue_create_info_count: 1,
        p_queue_create_infos: &queue_info,
        ..Default::default()
    };
    let device = match unsafe { vk.instance.create_device(physical_device, &device_info, None) } {
        Ok(d) => d,
        Err(_) => {
            unsafe { vk.instance.destroy_instance(None) };
            return None;
        }
    };
    Some(ProbeDevice { vk, device })
}

pub fn probe_shaders_on_device(cache_dir: &str) -> i32 {
    let Some(probe) = create_instance_and_device() else {
        return K_PROBE_NO_VULKAN;
    };
    let mut rejected = 0;
    for id in RESOURCE_IDS {
        let spirv = load_cached_spirv(cache_dir, id);
        if spirv.is_empty() || spirv.len() % 4 != 0 {
            return K_PROBE_MISSING_SPIRV;
        }
        let info = vk::ShaderModuleCreateInfo {
            code_size: spirv.len(),
            p_code: spirv.as_ptr() as *const u32,
            ..Default::default()
        };
        match unsafe { probe.device.create_shader_module(&info, None) } {
            Ok(module) => unsafe { probe.device.destroy_shader_module(module, None) },
            Err(_) => rejected += 1,
        }
    }
    if rejected == 0 {
        K_OK
    } else {
        K_PROBE_DRIVER_REJECTED
    }
}

pub fn device_supports_float16() -> bool {
    let Some(vk) = create_probe_instance(vk::API_VERSION_1_1) else {
        return false;
    };
    let phys = match unsafe { vk.instance.enumerate_physical_devices() } {
        Ok(p) if !p.is_empty() => p,
        _ => {
            unsafe { vk.instance.destroy_instance(None) };
            return false;
        }
    };
    let mut fp16 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default();
    features2.p_next = &mut fp16 as *mut _ as *mut std::ffi::c_void;
    let mut ok = false;
    for pd in phys {
        fp16.shader_float16 = vk::FALSE;
        fp16.shader_int8 = vk::FALSE;
        unsafe { vk.instance.get_physical_device_features2(pd, &mut features2) };
        if fp16.shader_float16 == vk::TRUE {
            ok = true;
            break;
        }
    }
    unsafe { vk.instance.destroy_instance(None) };
    ok
}

pub fn device_supports_vulkan_memory_model() -> bool {
    let Some(vk) = create_probe_instance(vk::API_VERSION_1_2) else {
        return false;
    };
    let phys = match unsafe { vk.instance.enumerate_physical_devices() } {
        Ok(p) if !p.is_empty() => p,
        _ => {
            unsafe { vk.instance.destroy_instance(None) };
            return false;
        }
    };
    let mut ok = false;
    for pd in phys {
        let props = unsafe { vk.instance.get_physical_device_properties(pd) };
        if props.api_version >= vk::API_VERSION_1_2 {
            let mut vk12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut features2 = vk::PhysicalDeviceFeatures2::default();
            features2.p_next = &mut vk12 as *mut _ as *mut std::ffi::c_void;
            unsafe { vk.instance.get_physical_device_features2(pd, &mut features2) };
            if vk12.vulkan_memory_model == vk::TRUE {
                ok = true;
                break;
            }
        } else {
            let exts = match unsafe { vk.instance.enumerate_device_extension_properties(pd) } {
                Ok(e) => e,
                Err(_) => continue,
            };
            for ext in exts {
                if let Ok(name) = ext.extension_name_as_c_str() {
                    if name == c"VK_KHR_vulkan_memory_model" {
                        ok = true;
                        break;
                    }
                }
            }
            if ok {
                break;
            }
        }
    }
    unsafe { vk.instance.destroy_instance(None) };
    ok
}

// ---------------------------------------------------------------------------
// C ABI for the C++ bridge (android_vk_probe.cpp).
// ---------------------------------------------------------------------------

unsafe fn cstr<'a>(p: *const c_char) -> Option<&'a CStr> {
    if p.is_null() {
        None
    } else {
        Some(CStr::from_ptr(p))
    }
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_vk_probe_shaders(cache_dir: *const c_char) -> i32 {
    let Some(dir) = cstr(cache_dir) else {
        return K_PROBE_MISSING_SPIRV;
    };
    match dir.to_str() {
        Ok(s) => probe_shaders_on_device(s),
        Err(_) => K_PROBE_MISSING_SPIRV,
    }
}

#[no_mangle]
pub extern "C" fn lsfg_vk_device_supports_float16() -> i32 {
    device_supports_float16() as i32
}

#[no_mangle]
pub extern "C" fn lsfg_vk_device_supports_vulkan_memory_model() -> i32 {
    device_supports_vulkan_memory_model() as i32
}