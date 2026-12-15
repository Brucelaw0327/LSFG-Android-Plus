//! Rust port of LSFG-Android-Application/app/src/main/cpp/android_vk_session.cpp.
//!
//! Persistent Vulkan instance/device for the LSFG Android session, with the
//! command-buffer/fence ring and surface extension detection. Eventually the
//! render loop will be ported into this crate as well.

use std::ffi::CStr;

use ash::vk;
use ash::vk::Handle;
use ash::{Entry, Instance};

pub const K_SESSION_NO_VULKAN: i32 = -20;
pub const K_SESSION_NO_SUITABLE_GPU: i32 = -21;
pub const K_SESSION_MISSING_EXTENSION: i32 = -22;
pub const K_SESSION_DEVICE_CREATE_FAILED: i32 = -23;
pub const K_SESSION_ALREADY_INITIALIZED: i32 = -24;
pub const K_OK: i32 = 0;
pub const K_COMMAND_RING_SIZE: usize = 8;

const REQUIRED_DEVICE_EXTENSIONS: &[&CStr] = &[
    c"VK_KHR_external_memory",
    c"VK_KHR_external_memory_fd",
    c"VK_KHR_external_semaphore",
    c"VK_KHR_external_semaphore_fd",
    c"VK_ANDROID_external_memory_android_hardware_buffer",
    c"VK_KHR_sampler_ycbcr_conversion",
    c"VK_KHR_dedicated_allocation",
    c"VK_KHR_get_memory_requirements2",
    c"VK_KHR_bind_memory2",
    c"VK_KHR_maintenance1",
];

const OPTIONAL_DEVICE_EXTENSIONS: &[&CStr] = &[
    c"VK_EXT_robustness2",
    c"VK_EXT_queue_family_foreign",
    c"VK_KHR_swapchain",
];

const OPTIONAL_INSTANCE_EXTENSIONS: &[&CStr] = &[
    c"VK_KHR_surface",
    c"VK_KHR_android_surface",
];

fn has_extension(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter()
        .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
}

pub struct VkSession {
    pub entry: Entry,
    pub instance: Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub compute_queue: vk::Queue,
    pub compute_family_idx: u32,
    pub command_pool: vk::CommandPool,
    pub ring_command_buffers: [vk::CommandBuffer; K_COMMAND_RING_SIZE],
    pub ring_fences: [vk::Fence; K_COMMAND_RING_SIZE],
    pub ring_fence_armed: [bool; K_COMMAND_RING_SIZE],
    pub ring_next: u32,
    pub device_uuid: u64,
    pub has_robustness2: bool,
    pub has_queue_family_foreign: bool,
    pub has_swapchain: bool,
}

impl Drop for VkSession {
    fn drop(&mut self) {
        unsafe {
            if self.device.handle() != vk::Device::null() {
                for i in 0..K_COMMAND_RING_SIZE {
                    if self.ring_fences[i] != vk::Fence::null() && self.ring_fence_armed[i] {
                        let _ = self.device.wait_for_fences(
                            &[self.ring_fences[i]],
                            true,
                            500_000_000,
                        );
                        self.ring_fence_armed[i] = false;
                    }
                }
                for i in 0..K_COMMAND_RING_SIZE {
                    if self.ring_fences[i] != vk::Fence::null() {
                        self.device.destroy_fence(self.ring_fences[i], None);
                    }
                    self.ring_command_buffers[i] = vk::CommandBuffer::null();
                }
                if self.command_pool != vk::CommandPool::null() {
                    self.device.destroy_command_pool(self.command_pool, None);
                }
                let _ = self.device.device_wait_idle();
                self.device.destroy_device(None);
            }
            if self.instance.handle() != vk::Instance::null() {
                self.instance.destroy_instance(None);
            }
        }
    }
}

impl VkSession {
    pub fn create() -> Result<Self, i32> {
        let entry = unsafe { Entry::load() }.map_err(|_| K_SESSION_NO_VULKAN)?;
        let instance_exts = unsafe {
            entry.enumerate_instance_extension_properties(None)
        }
        .map_err(|_| K_SESSION_NO_VULKAN)?;

        let mut enabled_instance_exts: Vec<&CStr> = Vec::new();
        let mut has_surface_exts = true;
        for &ext in OPTIONAL_INSTANCE_EXTENSIONS {
            if has_extension(&instance_exts, ext) {
                enabled_instance_exts.push(ext);
            } else {
                has_surface_exts = false;
            }
        }

        let app_info = vk::ApplicationInfo {
            p_application_name: c"lsfg-android".as_ptr(),
            application_version: vk::make_api_version(0, 0, 1, 0),
            p_engine_name: c"lsfg-vk".as_ptr(),
            engine_version: vk::make_api_version(0, 1, 0, 0),
            api_version: vk::API_VERSION_1_2,
            ..Default::default()
        };
        let ext_ptrs: Vec<*const std::ffi::c_char> =
            enabled_instance_exts.iter().map(|e| e.as_ptr()).collect();
        let inst_info = vk::InstanceCreateInfo {
            p_application_info: &app_info,
            enabled_extension_count: ext_ptrs.len() as u32,
            pp_enabled_extension_names: if ext_ptrs.is_empty() {
                std::ptr::null()
            } else {
                ext_ptrs.as_ptr()
            },
            ..Default::default()
        };
        let instance = unsafe { entry.create_instance(&inst_info, None) }
            .map_err(|_| K_SESSION_NO_VULKAN)?;

        let physical_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|_| K_SESSION_NO_VULKAN)?;
        let mut physical_device = vk::PhysicalDevice::null();
        for pd in physical_devices {
            let Ok(exts) = (unsafe { instance.enumerate_device_extension_properties(pd) }) else {
                continue;
            };
            let ok = REQUIRED_DEVICE_EXTENSIONS
                .iter()
                .all(|req| has_extension(&exts, req));
            if ok {
                physical_device = pd;
                break;
            }
        }
        if physical_device == vk::PhysicalDevice::null() {
            unsafe { instance.destroy_instance(None) };
            return Err(K_SESSION_MISSING_EXTENSION);
        }

        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        let device_uuid = (u64::from(props.vendor_id) << 32) | u64::from(props.device_id);

        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let mut compute_family_idx = None;
        for (i, family) in queue_families.iter().enumerate() {
            if family.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                compute_family_idx = Some(i as u32);
                break;
            }
        }
        let Some(compute_family_idx) = compute_family_idx else {
            unsafe { instance.destroy_instance(None) };
            return Err(K_SESSION_NO_SUITABLE_GPU);
        };

        let available_exts =
            unsafe { instance.enumerate_device_extension_properties(physical_device) }
                .map_err(|_| {
                    unsafe { instance.destroy_instance(None) };
                    K_SESSION_MISSING_EXTENSION
                })?;
        let mut enabled_exts: Vec<&CStr> = REQUIRED_DEVICE_EXTENSIONS.to_vec();
        let mut has_robustness2 = false;
        let mut has_queue_family_foreign = false;
        let mut has_swapchain_dev_ext = false;
        for &opt in OPTIONAL_DEVICE_EXTENSIONS {
            if has_extension(&available_exts, opt) {
                enabled_exts.push(opt);
                if opt == c"VK_EXT_robustness2" {
                    has_robustness2 = true;
                } else if opt == c"VK_EXT_queue_family_foreign" {
                    has_queue_family_foreign = true;
                } else if opt == c"VK_KHR_swapchain" {
                    has_swapchain_dev_ext = true;
                }
            }
        }
        let has_swapchain = has_surface_exts && has_swapchain_dev_ext;

        let api12 = props.api_version >= vk::API_VERSION_1_2;
        let api13 = props.api_version >= vk::API_VERSION_1_3;
        if !api12 && has_extension(&available_exts, c"VK_KHR_timeline_semaphore") {
            enabled_exts.push(c"VK_KHR_timeline_semaphore");
        }
        let has_sync2_ext = has_extension(&available_exts, c"VK_KHR_synchronization2");
        if !api13 && has_sync2_ext {
            enabled_exts.push(c"VK_KHR_synchronization2");
        }
        if !api12 && has_extension(&available_exts, c"VK_KHR_vulkan_memory_model") {
            enabled_exts.push(c"VK_KHR_vulkan_memory_model");
        }

        let mut mem_model_query = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
        let mut features2_query = vk::PhysicalDeviceFeatures2::default();
        features2_query.p_next = &mut mem_model_query as *mut _ as *mut std::ffi::c_void;
        unsafe { instance.get_physical_device_features2(physical_device, &mut features2_query) };
        let has_mem_model = mem_model_query.vulkan_memory_model == vk::TRUE;

        let mut robustness2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        robustness2.null_descriptor = vk::TRUE;
        let mut mem_model = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
        mem_model.p_next = if has_robustness2 {
            &mut robustness2 as *mut _ as *mut std::ffi::c_void
        } else {
            std::ptr::null_mut()
        };
        mem_model.vulkan_memory_model = if has_mem_model { vk::TRUE } else { vk::FALSE };
        let enable_sync2 = api13 || has_sync2_ext;
        let mut sync2 = vk::PhysicalDeviceSynchronization2Features::default();
        sync2.p_next = &mut mem_model as *mut _ as *mut std::ffi::c_void;
        sync2.synchronization2 = vk::TRUE;
        let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
        timeline.p_next = if enable_sync2 {
            &mut sync2 as *mut _ as *mut std::ffi::c_void
        } else {
            &mut mem_model as *mut _ as *mut std::ffi::c_void
        };
        timeline.timeline_semaphore = vk::TRUE;
        let mut ycbcr = vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default();
        ycbcr.p_next = &mut timeline as *mut _ as *mut std::ffi::c_void;
        ycbcr.sampler_ycbcr_conversion = vk::TRUE;

        let priority = 1.0f32;
        let queue_info = vk::DeviceQueueCreateInfo {
            queue_family_index: compute_family_idx,
            queue_count: 1,
            p_queue_priorities: &priority,
            ..Default::default()
        };
        let enabled_ext_ptrs: Vec<*const std::ffi::c_char> =
            enabled_exts.iter().map(|e| e.as_ptr()).collect();
        let dev_info = vk::DeviceCreateInfo {
            p_next: &ycbcr as *const _ as *const std::ffi::c_void,
            queue_create_info_count: 1,
            p_queue_create_infos: &queue_info,
            enabled_extension_count: enabled_ext_ptrs.len() as u32,
            pp_enabled_extension_names: enabled_ext_ptrs.as_ptr(),
            ..Default::default()
        };
        let device = match unsafe { instance.create_device(physical_device, &dev_info, None) } {
            Ok(d) => d,
            Err(_) => {
                unsafe { instance.destroy_instance(None) };
                return Err(K_SESSION_DEVICE_CREATE_FAILED);
            }
        };
        let compute_queue = unsafe { device.get_device_queue(compute_family_idx, 0) };

        let pool_info = vk::CommandPoolCreateInfo {
            flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            queue_family_index: compute_family_idx,
            ..Default::default()
        };
        let command_pool = match unsafe { device.create_command_pool(&pool_info, None) } {
            Ok(p) => p,
            Err(_) => {
                unsafe {
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(K_SESSION_DEVICE_CREATE_FAILED);
            }
        };

        let cbai = vk::CommandBufferAllocateInfo {
            command_pool,
            level: vk::CommandBufferLevel::PRIMARY,
            command_buffer_count: K_COMMAND_RING_SIZE as u32,
            ..Default::default()
        };
        let cbs = match unsafe { device.allocate_command_buffers(&cbai) } {
            Ok(v) if v.len() == K_COMMAND_RING_SIZE => v,
            _ => {
                unsafe {
                    device.destroy_command_pool(command_pool, None);
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(K_SESSION_DEVICE_CREATE_FAILED);
            }
        };
        let mut ring_command_buffers = [vk::CommandBuffer::null(); K_COMMAND_RING_SIZE];
        ring_command_buffers.copy_from_slice(&cbs);

        let mut ring_fences = [vk::Fence::null(); K_COMMAND_RING_SIZE];
        for i in 0..K_COMMAND_RING_SIZE {
            let fi = vk::FenceCreateInfo::default();
            match unsafe { device.create_fence(&fi, None) } {
                Ok(f) => ring_fences[i] = f,
                Err(_) => {
                    unsafe {
                        for j in 0..i {
                            device.destroy_fence(ring_fences[j], None);
                        }
                        device.destroy_command_pool(command_pool, None);
                        device.destroy_device(None);
                        instance.destroy_instance(None);
                    }
                    return Err(K_SESSION_DEVICE_CREATE_FAILED);
                }
            }
        }

        Ok(Self {
            entry,
            instance,
            physical_device,
            device,
            compute_queue,
            compute_family_idx,
            command_pool,
            ring_command_buffers,
            ring_fences,
            ring_fence_armed: [false; K_COMMAND_RING_SIZE],
            ring_next: 0,
            device_uuid,
            has_robustness2,
            has_queue_family_foreign,
            has_swapchain,
        })
    }

    pub fn acquire_command_ring(&mut self) -> Option<(vk::CommandBuffer, vk::Fence)> {
        if self.device.handle() == vk::Device::null() {
            return None;
        }
        let idx = self.ring_next as usize % K_COMMAND_RING_SIZE;
        self.ring_next = (self.ring_next + 1) % K_COMMAND_RING_SIZE as u32;
        let fence = self.ring_fences[idx];
        let cb = self.ring_command_buffers[idx];
        if self.ring_fence_armed[idx] {
            let r = unsafe { self.device.wait_for_fences(&[fence], true, 500_000_000) };
            if r.is_err() {
                return None;
            }
            if unsafe { self.device.reset_fences(&[fence]) }.is_err() {
                return None;
            }
            self.ring_fence_armed[idx] = false;
        }
        if unsafe {
            self.device
                .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
        }
        .is_err()
        {
            return None;
        }
        Some((cb, fence))
    }

    pub fn submit_command_ring(&mut self, cb: vk::CommandBuffer, fence: vk::Fence) -> bool {
        if self.device.handle() == vk::Device::null() || cb == vk::CommandBuffer::null() {
            return false;
        }
        let si = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: &cb,
            ..Default::default()
        };
        if unsafe { self.device.queue_submit(self.compute_queue, &[si], fence) }.is_err() {
            return false;
        }
        for i in 0..K_COMMAND_RING_SIZE {
            if self.ring_fences[i] == fence {
                self.ring_fence_armed[i] = true;
                break;
            }
        }
        true
    }

    pub fn wait_command_ring(&mut self, fence: vk::Fence) -> bool {
        if self.device.handle() == vk::Device::null() || fence == vk::Fence::null() {
            return true;
        }
        let mut armed = false;
        for i in 0..K_COMMAND_RING_SIZE {
            if self.ring_fences[i] == fence && self.ring_fence_armed[i] {
                armed = true;
                break;
            }
        }
        if !armed {
            return true;
        }
        if unsafe { self.device.wait_for_fences(&[fence], true, 500_000_000) }.is_err() {
            return false;
        }
        true
    }
}

// ---------------------------------------------------------------------------
// C ABI test hooks for standalone on-device validation.
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Default)]
pub struct LsfgVkSessionInfo {
    pub device_uuid: u64,
    pub compute_family_idx: u32,
    pub has_robustness2: u32,
    pub has_queue_family_foreign: u32,
    pub has_swapchain: u32,
}

type SessionHandle = *mut VkSession;

#[no_mangle]
pub unsafe extern "C" fn lsfg_vk_session_create(
    out_handle: *mut SessionHandle,
    out_info: *mut LsfgVkSessionInfo,
) -> i32 {
    let session = match VkSession::create() {
        Ok(s) => s,
        Err(code) => return code,
    };
    if !out_info.is_null() {
        *out_info = LsfgVkSessionInfo {
            device_uuid: session.device_uuid,
            compute_family_idx: session.compute_family_idx,
            has_robustness2: session.has_robustness2 as u32,
            has_queue_family_foreign: session.has_queue_family_foreign as u32,
            has_swapchain: session.has_swapchain as u32,
        };
    }
    *out_handle = Box::into_raw(Box::new(session));
    K_OK
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_vk_session_destroy(handle: SessionHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_vk_session_acquire(
    handle: SessionHandle,
    out_cb: *mut u64,
    out_fence: *mut u64,
) -> i32 {
    let Some(s) = handle.as_mut() else { return 0 };
    match s.acquire_command_ring() {
        Some((cb, fence)) => {
            if !out_cb.is_null() {
                *out_cb = cb.as_raw();
            }
            if !out_fence.is_null() {
                *out_fence = fence.as_raw();
            }
            1
        }
        None => 0,
    }
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_vk_session_submit(
    handle: SessionHandle,
    cb_raw: u64,
    fence_raw: u64,
) -> i32 {
    let Some(s) = handle.as_mut() else { return 0 };
    s.submit_command_ring(
        vk::CommandBuffer::from_raw(cb_raw),
        vk::Fence::from_raw(fence_raw),
    ) as i32
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_vk_session_wait(handle: SessionHandle, fence_raw: u64) -> i32 {
    let Some(s) = handle.as_mut() else { return 0 };
    s.wait_command_ring(vk::Fence::from_raw(fence_raw)) as i32
}