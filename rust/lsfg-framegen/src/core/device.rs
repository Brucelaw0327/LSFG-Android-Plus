use std::ffi::{c_char, c_void, CStr};
use std::path::PathBuf;
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};
use std::fs;

use ash::vk;
use ash::Device as AshDevice;

use crate::error::VulkanError;
use super::{Image, Instance};

static PIPELINE_CACHE_PATH: OnceLock<Mutex<Option<String>>> = OnceLock::new();

/// Set the file path used to load/save the Vulkan driver pipeline cache.
/// Must be called before a Device is constructed; empty disables caching.
pub fn set_pipeline_cache_path(path: &str) {
    let cell = PIPELINE_CACHE_PATH.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock().unwrap();
    *guard = if path.is_empty() { None } else { Some(path.to_string()) };
}

fn pipeline_cache_path() -> Option<String> {
    PIPELINE_CACHE_PATH
        .get()
        .and_then(|cell| cell.lock().unwrap().clone())
}

pub(crate) struct DeviceCore {
    pub(crate) instance: Instance,
    pub(crate) device: AshDevice,
    pub(crate) physical_device: vk::PhysicalDevice,
    pub(crate) compute_family_idx: u32,
    pub(crate) compute_queue: vk::Queue,
    pub(crate) null_descriptor_supported: bool,
    pub(crate) api13: bool,
    pub(crate) shader_float16: bool,
    pub(crate) external_semaphore_fd: bool,
    pub(crate) pipeline_cache: Option<vk::PipelineCache>,
    pipeline_cache_path: Option<PathBuf>,
}

impl DeviceCore {
    pub(crate) fn ash_instance(&self) -> &ash::Instance {
        self.instance.ash_instance()
    }

    pub(crate) fn handle(&self) -> vk::Device {
        self.device.handle()
    }

    pub(crate) fn ash_device(&self) -> &AshDevice {
        &self.device
    }
}

impl Drop for DeviceCore {
    fn drop(&mut self) {
        if let Some(cache) = self.pipeline_cache.take() {
            if let Some(path) = &self.pipeline_cache_path {
                if let Ok(data) = unsafe { self.device.get_pipeline_cache_data(cache) } {
                    if !data.is_empty() {
                        let _ = fs::write(path, &data);
                    }
                }
            }
            unsafe { self.device.destroy_pipeline_cache(cache, None) };
        }
        unsafe { self.device.destroy_device(None) };
    }
}

fn has_extension(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter()
        .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
}

#[derive(Clone)]
pub struct Device {
    // Dropped before core so the fallback image releases its core reference first.
    fallback_descriptor_image: Option<Arc<Image>>,
    pub(crate) core: Arc<DeviceCore>,
}

impl Device {
    pub fn new(instance: &Instance, device_uuid: u64) -> Result<Self, VulkanError> {
        let inst = instance.ash_instance();

        let devices = unsafe { inst.enumerate_physical_devices() }
            .map_err(|res| VulkanError::new(res, "Failed to enumerate physical devices"))?;
        if devices.is_empty() {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "Failed to enumerate physical devices",
            ));
        }

        let mut physical_device = None;
        let mut api_version = vk::API_VERSION_1_0;
        for &dev in &devices {
            let props = unsafe { inst.get_physical_device_properties(dev) };
            let uuid = (u64::from(props.vendor_id) << 32) | u64::from(props.device_id);
            if device_uuid == uuid || device_uuid == 0x1463_ABAC {
                physical_device = Some(dev);
                api_version = props.api_version;
                break;
            }
        }
        let physical_device = physical_device.ok_or_else(|| {
            VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "Could not find physical device with UUID",
            )
        })?;

        let api12 = api_version >= vk::API_VERSION_1_2;
        let api13 = api_version >= vk::API_VERSION_1_3;

        let queue_families = unsafe { inst.get_physical_device_queue_family_properties(physical_device) };
        let mut compute_family_idx = None;
        for (i, family) in queue_families.iter().enumerate() {
            if family.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                compute_family_idx = Some(i as u32);
            }
        }
        let compute_family_idx = compute_family_idx.ok_or_else(|| {
            VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "No compute queue family found",
            )
        })?;

        let available_extensions = unsafe {
            inst.enumerate_device_extension_properties(physical_device)
        }
        .map_err(|res| VulkanError::new(res, "Failed to enumerate device extensions"))?;

        let mut enabled_extensions: Vec<&CStr> = Vec::new();
        let required_extensions: &[&CStr] = if cfg!(target_os = "android") {
            &[
                c"VK_ANDROID_external_memory_android_hardware_buffer",
                c"VK_KHR_external_memory",
                c"VK_KHR_sampler_ycbcr_conversion",
                c"VK_KHR_dedicated_allocation",
                c"VK_KHR_get_memory_requirements2",
                c"VK_KHR_bind_memory2",
                c"VK_KHR_maintenance1",
            ]
        } else {
            &[
                c"VK_KHR_external_memory_fd",
                c"VK_KHR_external_semaphore_fd",
            ]
        };
        for &ext in required_extensions {
            if !has_extension(&available_extensions, ext) {
                let name = ext.to_string_lossy();
                return Err(VulkanError::new(
                    vk::Result::ERROR_EXTENSION_NOT_PRESENT,
                    format!("Missing required device extension: {name}"),
                ));
            }
            enabled_extensions.push(ext);
        }

        let has_robustness2 = has_extension(&available_extensions, c"VK_EXT_robustness2");
        if has_robustness2 {
            enabled_extensions.push(c"VK_EXT_robustness2");
        }

        // Optional FD extensions: required for OPAQUE_FD external images and
        // importing/exporting sync FDs, but not all Android drivers advertise
        // them (AHB import works without VK_KHR_external_memory_fd).
        let external_memory_fd =
            has_extension(&available_extensions, c"VK_KHR_external_memory_fd");
        if external_memory_fd {
            enabled_extensions.push(c"VK_KHR_external_memory_fd");
        }
        let external_semaphore = has_extension(&available_extensions, c"VK_KHR_external_semaphore");
        let external_semaphore_fd = external_semaphore
            && has_extension(&available_extensions, c"VK_KHR_external_semaphore_fd");
        if external_semaphore_fd {
            enabled_extensions.push(c"VK_KHR_external_semaphore");
            enabled_extensions.push(c"VK_KHR_external_semaphore_fd");
        }

        let has_sync2_ext = has_extension(&available_extensions, c"VK_KHR_synchronization2");
        if !api13 && has_sync2_ext {
            enabled_extensions.push(c"VK_KHR_synchronization2");
        }

        let has_timeline_sem_ext =
            has_extension(&available_extensions, c"VK_KHR_timeline_semaphore");
        if !api12 {
            if !has_timeline_sem_ext {
                return Err(VulkanError::new(
                    vk::Result::ERROR_EXTENSION_NOT_PRESENT,
                    "VK_KHR_timeline_semaphore not available on this device (apiVersion < 1.2 and the extension is absent)",
                ));
            }
            enabled_extensions.push(c"VK_KHR_timeline_semaphore");
        }

        let has_vulkan_memory_model_ext =
            has_extension(&available_extensions, c"VK_KHR_vulkan_memory_model");
        if !api12 && has_vulkan_memory_model_ext {
            enabled_extensions.push(c"VK_KHR_vulkan_memory_model");
        }

        let has_float16_ext_name =
            has_extension(&available_extensions, c"VK_KHR_shader_float16_int8");
        if !api12 && has_float16_ext_name {
            enabled_extensions.push(c"VK_KHR_shader_float16_int8");
        }

        // Probe features with the boosted chain shape matching the C++ code.
        let mut fp16_probe = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        let mut vk12_probe = vk::PhysicalDeviceVulkan12Features::default();
        let mut vk13_probe = vk::PhysicalDeviceVulkan13Features::default();
        let mut probe_next: *mut c_void = &mut fp16_probe as *mut _ as *mut c_void;
        if api12 {
            vk12_probe.p_next = probe_next;
            probe_next = &mut vk12_probe as *mut _ as *mut c_void;
        }
        if api13 {
            vk13_probe.p_next = probe_next;
            probe_next = &mut vk13_probe as *mut _ as *mut c_void;
        }
        let mut feats_probe = vk::PhysicalDeviceFeatures2::default();
        feats_probe.p_next = probe_next;
        unsafe { inst.get_physical_device_features2(physical_device, &mut feats_probe) };

        let has_float16 = fp16_probe.shader_float16 == vk::TRUE;
        let probed_core = feats_probe.features;
        let has_vulkan_memory_model_core = api12 && vk12_probe.vulkan_memory_model == vk::TRUE;
        let has_timeline_sem_core = api12 && vk12_probe.timeline_semaphore == vk::TRUE;
        let has_sync2_core = api13 && vk13_probe.synchronization2 == vk::TRUE;

        let mut enabled_core_features = vk::PhysicalDeviceFeatures::default();
        enabled_core_features.shader_storage_image_extended_formats =
            probed_core.shader_storage_image_extended_formats;
        enabled_core_features.shader_storage_image_read_without_format =
            probed_core.shader_storage_image_read_without_format;
        enabled_core_features.shader_storage_image_write_without_format =
            probed_core.shader_storage_image_write_without_format;
        enabled_core_features.shader_int16 = probed_core.shader_int16;

        let mut robustness2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        robustness2.null_descriptor = vk::TRUE;
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut sync2_feat = vk::PhysicalDeviceSynchronization2Features::default();
        let mut timeline_feat = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
        let mut mem_model_feat = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
        let mut fp16_feat = vk::PhysicalDeviceShaderFloat16Int8Features::default();

        let feature_chain_head: *mut c_void;
        if api13 {
            features13.p_next = if has_robustness2 {
                &mut robustness2 as *mut _ as *mut c_void
            } else {
                ptr::null_mut()
            };
            features13.synchronization2 = if has_sync2_core { vk::TRUE } else { vk::FALSE };
            features12.p_next = &mut features13 as *mut _ as *mut c_void;
            features12.shader_float16 = if has_float16 { vk::TRUE } else { vk::FALSE };
            features12.timeline_semaphore =
                if has_timeline_sem_core { vk::TRUE } else { vk::FALSE };
            features12.vulkan_memory_model =
                if has_vulkan_memory_model_core { vk::TRUE } else { vk::FALSE };
            feature_chain_head = &mut features12 as *mut _ as *mut c_void;
        } else {
            let mut next: *mut c_void = if has_robustness2 {
                &mut robustness2 as *mut _ as *mut c_void
            } else {
                ptr::null_mut()
            };
            if has_sync2_ext {
                sync2_feat.p_next = next;
                sync2_feat.synchronization2 = vk::TRUE;
                next = &mut sync2_feat as *mut _ as *mut c_void;
            }
            timeline_feat.p_next = next;
            timeline_feat.timeline_semaphore = vk::TRUE;
            next = &mut timeline_feat as *mut _ as *mut c_void;
            let mem_model_ok = if api12 {
                has_vulkan_memory_model_core
            } else {
                has_vulkan_memory_model_ext
            };
            if mem_model_ok {
                mem_model_feat.p_next = next;
                mem_model_feat.vulkan_memory_model = vk::TRUE;
                next = &mut mem_model_feat as *mut _ as *mut c_void;
            }
            if has_float16 {
                fp16_feat.p_next = next;
                fp16_feat.shader_float16 = vk::TRUE;
                next = &mut fp16_feat as *mut _ as *mut c_void;
            }
            feature_chain_head = next;
        }

        let mut enabled_features2 = vk::PhysicalDeviceFeatures2::default();
        enabled_features2.p_next = feature_chain_head;
        enabled_features2.features = enabled_core_features;

        let queue_priority: f32 = 1.0;
        let compute_queue_desc = vk::DeviceQueueCreateInfo {
            queue_family_index: compute_family_idx,
            queue_count: 1,
            p_queue_priorities: &queue_priority,
            ..Default::default()
        };
        let extension_ptrs: Vec<*const c_char> =
            enabled_extensions.iter().map(|ext| ext.as_ptr()).collect();
        let device_create_info = vk::DeviceCreateInfo {
            p_next: &enabled_features2 as *const _ as *const c_void,
            queue_create_info_count: 1,
            p_queue_create_infos: &compute_queue_desc,
            enabled_extension_count: extension_ptrs.len() as u32,
            pp_enabled_extension_names: extension_ptrs.as_ptr(),
            ..Default::default()
        };

        let ash_device = unsafe {
            inst.create_device(physical_device, &device_create_info, None)
        }
        .map_err(|res| VulkanError::new(res, "Failed to create logical device"))?;
        if ash_device.handle() == vk::Device::null() {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "Failed to create logical device",
            ));
        }

        let compute_queue = unsafe { ash_device.get_device_queue(compute_family_idx, 0) };

        let mut pipeline_cache = None;
        let mut stored_cache_path = None;
        if let Some(path) = pipeline_cache_path() {
            let initial = fs::read(&path).unwrap_or_default();
            let pc_info = vk::PipelineCacheCreateInfo {
                initial_data_size: initial.len(),
                p_initial_data: if initial.is_empty() {
                    ptr::null()
                } else {
                    initial.as_ptr() as *const c_void
                },
                ..Default::default()
            };
            if let Ok(cache) = unsafe { ash_device.create_pipeline_cache(&pc_info, None) } {
                if cache != vk::PipelineCache::null() {
                    pipeline_cache = Some(cache);
                    stored_cache_path = Some(PathBuf::from(path));
                }
            }
        }

        let core = Arc::new(DeviceCore {
            instance: instance.clone(),
            device: ash_device,
            physical_device,
            compute_family_idx,
            compute_queue,
            null_descriptor_supported: has_robustness2,
            api13,
            shader_float16: has_float16,
            external_semaphore_fd,
            pipeline_cache,
            pipeline_cache_path: stored_cache_path,
        });

        let mut device = Self {
            fallback_descriptor_image: None,
            core,
        };
        if !device.core.null_descriptor_supported {
            let img = Image::new(
                &device,
                vk::Extent2D { width: 1, height: 1 },
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
                vk::ImageAspectFlags::COLOR,
            )?;
            device.fallback_descriptor_image = Some(Arc::new(img));
        }
        Ok(device)
    }

    pub fn handle(&self) -> vk::Device {
        self.core.handle()
    }

    pub fn ash_device(&self) -> &AshDevice {
        self.core.ash_device()
    }

    pub fn ash_instance(&self) -> &ash::Instance {
        self.core.ash_instance()
    }

    pub(crate) fn core_arc(&self) -> Arc<DeviceCore> {
        self.core.clone()
    }

    pub fn get_physical_device(&self) -> vk::PhysicalDevice {
        self.core.physical_device
    }

    pub fn get_compute_family_idx(&self) -> u32 {
        self.core.compute_family_idx
    }

    pub fn get_compute_queue(&self) -> vk::Queue {
        self.core.compute_queue
    }

    pub fn supports_null_descriptor(&self) -> bool {
        self.core.null_descriptor_supported
    }

    pub fn supports_float16(&self) -> bool {
        self.core.shader_float16
    }

    pub fn supports_external_semaphore_fd(&self) -> bool {
        self.core.external_semaphore_fd
    }

    pub fn get_fallback_descriptor_image(&self) -> Option<&Image> {
        self.fallback_descriptor_image.as_deref()
    }

    pub fn cache(&self) -> vk::PipelineCache {
        self.core.pipeline_cache.unwrap_or(vk::PipelineCache::null())
    }

    /// Persist the driver pipeline cache to disk immediately, mirroring
    /// upstream `vkhelper::persistPipelineCache()` right after pipeline
    /// creation. That way a crash or forced process kill after the first
    /// session start does not lose the compiled-pipeline cache.
    pub fn persist_pipeline_cache(&self) {
        if let (Some(cache), Some(path)) = (
            self.core.pipeline_cache,
            self.core.pipeline_cache_path.as_ref(),
        ) {
            if let Ok(data) = unsafe { self.core.device.get_pipeline_cache_data(cache) } {
                if !data.is_empty() {
                    let _ = fs::write(path, &data);
                }
            }
        }
    }
}