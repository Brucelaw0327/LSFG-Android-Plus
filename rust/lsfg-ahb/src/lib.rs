//! Rust port of LSFG-Android-Application/app/src/main/cpp/ahb_image_bridge.cpp.
//!
//! Wraps AHardwareBuffer backing storage into VkImage/VkDeviceMemory using
//! the C++-created VulkanSession handles (raw VkInstance/VkPhysicalDevice/
//! VkDevice). Uses ash loaded against those existing handles.

use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Mutex};

use ash::vk::Handle;
use ash::vk;

pub const K_OK: i32 = 0;
pub const K_ERR_AHB_ALLOCATE: i32 = -30;
pub const K_ERR_AHB_PROPERTIES: i32 = -31;
pub const K_ERR_AHB_IMAGE_CREATE: i32 = -32;
pub const K_ERR_AHB_MEMORY_ALLOCATE: i32 = -33;
pub const K_ERR_AHB_BIND_MEMORY: i32 = -34;
pub const K_ERR_AHB_EXPORT_FD: i32 = -35;

const AHB_FORMAT_R8G8B8A8_UNORM: u32 = 1;
const AHB_FORMAT_R8G8B8X8_UNORM: u32 = 2;
const AHB_FORMAT_R8G8B8_UNORM: u32 = 3;
const AHB_FORMAT_R5G6B5_UNORM: u32 = 4;
const AHB_FORMAT_R16G16B16A16_FLOAT: u32 = 0x16;
const AHB_FORMAT_R10G10B10A2_UNORM: u32 = 0x2b;

const AHB_USAGE_GPU_SAMPLED_IMAGE: u64 = 1 << 8;
const AHB_USAGE_GPU_COLOR_OUTPUT: u64 = 1 << 9;
const AHB_USAGE_CPU_READ_OFTEN: u64 = 3;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LsfgAhbImage {
    pub ahb: *mut c_void,
    pub owns_ahb: u32,
    pub image: u64,
    pub memory: u64,
    pub extent_width: u32,
    pub extent_height: u32,
    pub format: i32,
    pub exported_fd: i32,
}

impl LsfgAhbImage {
    pub fn empty() -> Self {
        Self {
            ahb: ptr::null_mut(),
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
        pub fn AHardwareBuffer_allocate(
            desc: *const AhbDesc,
            out: *mut *mut c_void,
        ) -> i32;
        pub fn AHardwareBuffer_release(buffer: *mut c_void);
        pub fn AHardwareBuffer_describe(buffer: *const c_void, desc: *mut AhbDesc);
    }
}

#[cfg(target_os = "android")]
fn ahb_allocate(desc: &AhbDesc) -> Option<*mut c_void> {
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { ahb_ffi::AHardwareBuffer_allocate(desc, &mut ptr) };
    if rc == 0 && !ptr.is_null() {
        Some(ptr)
    } else {
        None
    }
}

#[cfg(not(target_os = "android"))]
fn ahb_allocate(_desc: &AhbDesc) -> Option<*mut c_void> {
    None
}

#[cfg(target_os = "android")]
fn ahb_release(handle: *mut c_void) {
    unsafe { ahb_ffi::AHardwareBuffer_release(handle) };
}

#[cfg(not(target_os = "android"))]
fn ahb_release(_handle: *mut c_void) {}

#[cfg(target_os = "android")]
fn ahb_describe(handle: *mut c_void) -> AhbDesc {
    let mut desc = AhbDesc::default();
    unsafe { ahb_ffi::AHardwareBuffer_describe(handle, &mut desc) };
    desc
}

#[cfg(not(target_os = "android"))]
fn ahb_describe(_handle: *mut c_void) -> AhbDesc {
    AhbDesc::default()
}

pub fn vk_to_ahb_format(fmt: vk::Format) -> u32 {
    match fmt {
        vk::Format::R8G8B8A8_UNORM => AHB_FORMAT_R8G8B8A8_UNORM,
        vk::Format::R8G8B8_UNORM => AHB_FORMAT_R8G8B8_UNORM,
        vk::Format::R5G6B5_UNORM_PACK16 => AHB_FORMAT_R5G6B5_UNORM,
        vk::Format::R16G16B16A16_SFLOAT => AHB_FORMAT_R16G16B16A16_FLOAT,
        vk::Format::A2B10G10R10_UNORM_PACK32 => AHB_FORMAT_R10G10B10A2_UNORM,
        _ => 0,
    }
}

pub fn ahb_to_vk_format(format: u32) -> vk::Format {
    match format {
        AHB_FORMAT_R8G8B8A8_UNORM | AHB_FORMAT_R8G8B8X8_UNORM => vk::Format::R8G8B8A8_UNORM,
        AHB_FORMAT_R8G8B8_UNORM => vk::Format::R8G8B8_UNORM,
        AHB_FORMAT_R5G6B5_UNORM => vk::Format::R5G6B5_UNORM_PACK16,
        AHB_FORMAT_R16G16B16A16_FLOAT => vk::Format::R16G16B16A16_SFLOAT,
        AHB_FORMAT_R10G10B10A2_UNORM => vk::Format::A2B10G10R10_UNORM_PACK32,
        _ => vk::Format::UNDEFINED,
    }
}

struct RawVk {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
}

/// Vulkan proc-address tables are immutable for a given VkDevice. Reloading
/// them via `ash::Entry::load()` (dlopen) + `ash::Device::load` (vkGetDeviceProcAddr)
/// four times per frame costs ~1ms of CPU on Android; cache by device handle.
static RAW_VK_CACHE: Mutex<Option<(u64, u64, Arc<RawVk>)>> = Mutex::new(None);

fn load_raw(instance_raw: u64, device_raw: u64) -> Option<Arc<RawVk>> {
    if instance_raw == 0 || device_raw == 0 {
        return None;
    }
    if let Ok(guard) = RAW_VK_CACHE.lock() {
        if let Some((inst, dev, cached)) = &*guard {
            if *inst == instance_raw && *dev == device_raw {
                return Some(Arc::clone(cached));
            }
        }
    }
    let entry = unsafe { ash::Entry::load() }.ok()?;
    let instance = unsafe {
        ash::Instance::load(entry.static_fn(), vk::Instance::from_raw(instance_raw))
    };
    let device = unsafe {
        ash::Device::load(instance.fp_v1_0(), vk::Device::from_raw(device_raw))
    };
    let raw = Arc::new(RawVk {
        _entry: entry,
        instance,
        device,
    });
    if let Ok(mut guard) = RAW_VK_CACHE.lock() {
        *guard = Some((instance_raw, device_raw, Arc::clone(&raw)));
    }
    Some(raw)
}

unsafe fn wrap_ahb_in_vkimage(
    instance_raw: u64,
    physical_raw: u64,
    device_raw: u64,
    ahb: *mut c_void,
    out: &mut LsfgAhbImage,
) -> i32 {
    let Some(vkctx) = load_raw(instance_raw, device_raw) else {
        return K_ERR_AHB_PROPERTIES;
    };
    let desc = ahb_describe(ahb);
    let ext = ash::android::external_memory_android_hardware_buffer::Device::new(
        &vkctx.instance,
        &vkctx.device,
    );
    let mut fmt_props = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
    let mut ahb_props = vk::AndroidHardwareBufferPropertiesANDROID::default();
    ahb_props.p_next = &mut fmt_props as *mut _ as *mut c_void;
    if unsafe {
        ext.get_android_hardware_buffer_properties(
            ahb as *const vk::AHardwareBuffer,
            &mut ahb_props,
        )
    }
    .is_err()
    {
        return K_ERR_AHB_PROPERTIES;
    }

    let mut effective_format = fmt_props.format;
    if effective_format == vk::Format::UNDEFINED {
        let hint = vk::Format::from_raw(out.format);
        if hint != vk::Format::UNDEFINED {
            effective_format = hint;
        } else {
            return K_ERR_AHB_IMAGE_CREATE;
        }
    }

    let ext_image_info = vk::ExternalMemoryImageCreateInfo {
        handle_types: vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID,
        ..Default::default()
    };
    let image_info = vk::ImageCreateInfo {
        p_next: &ext_image_info as *const _ as *const c_void,
        image_type: vk::ImageType::TYPE_2D,
        format: effective_format,
        extent: vk::Extent3D {
            width: desc.width,
            height: desc.height,
            depth: 1,
        },
        mip_levels: 1,
        array_layers: 1,
        samples: vk::SampleCountFlags::TYPE_1,
        tiling: vk::ImageTiling::OPTIMAL,
        usage: vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST,
        sharing_mode: vk::SharingMode::EXCLUSIVE,
        initial_layout: vk::ImageLayout::UNDEFINED,
        ..Default::default()
    };
    let image = match unsafe { vkctx.device.create_image(&image_info, None) } {
        Ok(i) => i,
        Err(_) => return K_ERR_AHB_IMAGE_CREATE,
    };
    out.image = image.as_raw();

    let physical = vk::PhysicalDevice::from_raw(physical_raw);
    let mem_props = unsafe {
        vkctx
            .instance
            .get_physical_device_memory_properties(physical)
    };
    let mut type_index = None;
    for i in 0..mem_props.memory_type_count.min(32) {
        if ahb_props.memory_type_bits & (1u32 << i) != 0 {
            type_index = Some(i);
            break;
        }
    }
    let Some(memory_type_index) = type_index else {
        return K_ERR_AHB_MEMORY_ALLOCATE;
    };

    let dedicated = vk::MemoryDedicatedAllocateInfo {
        image,
        ..Default::default()
    };
    let import_info = vk::ImportAndroidHardwareBufferInfoANDROID {
        p_next: &dedicated as *const _ as *const c_void,
        buffer: ahb as *mut vk::AHardwareBuffer,
        ..Default::default()
    };
    let alloc_info = vk::MemoryAllocateInfo {
        p_next: &import_info as *const _ as *const c_void,
        allocation_size: ahb_props.allocation_size,
        memory_type_index,
        ..Default::default()
    };
    let memory = match unsafe { vkctx.device.allocate_memory(&alloc_info, None) } {
        Ok(m) => m,
        Err(_) => return K_ERR_AHB_MEMORY_ALLOCATE,
    };
    out.memory = memory.as_raw();

    if unsafe { vkctx.device.bind_image_memory(image, memory, 0) }.is_err() {
        return K_ERR_AHB_BIND_MEMORY;
    }
    out.format = effective_format.as_raw();
    out.extent_width = desc.width;
    out.extent_height = desc.height;
    K_OK
}

fn try_export_opaque_fd(instance_raw: u64, device_raw: u64, memory_raw: u64) -> i32 {
    let Some(vkctx) = load_raw(instance_raw, device_raw) else {
        return -1;
    };
    let ext = ash::khr::external_memory_fd::Device::new(&vkctx.instance, &vkctx.device);
    let info = vk::MemoryGetFdInfoKHR {
        memory: vk::DeviceMemory::from_raw(memory_raw),
        handle_type: vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
        ..Default::default()
    };
    match unsafe { ext.get_memory_fd(&info) } {
        Ok(fd) => fd,
        Err(_) => -1,
    }
}

pub unsafe fn destroy_ahb_image_inner(
    instance_raw: u64,
    device_raw: u64,
    img: &mut LsfgAhbImage,
) {
    if img.exported_fd >= 0 {
        libc::close(img.exported_fd);
        img.exported_fd = -1;
    }
    if let Some(vkctx) = load_raw(instance_raw, device_raw) {
        if img.image != 0 {
            unsafe {
                vkctx
                    .device
                    .destroy_image(vk::Image::from_raw(img.image), None)
            };
            img.image = 0;
        }
        if img.memory != 0 {
            unsafe {
                vkctx
                    .device
                    .free_memory(vk::DeviceMemory::from_raw(img.memory), None)
            };
            img.memory = 0;
        }
    }
    if img.owns_ahb != 0 && !img.ahb.is_null() {
        ahb_release(img.ahb);
    }
    img.ahb = ptr::null_mut();
    img.owns_ahb = 0;
    img.extent_width = 0;
    img.extent_height = 0;
    img.format = vk::Format::UNDEFINED.as_raw();
}

// ---------------------------------------------------------------------------
// C ABI for the C++ bridge (ahb_image_bridge.cpp).
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn lsfg_ahb_create_image(
    instance_raw: u64,
    physical_raw: u64,
    device_raw: u64,
    w: u32,
    h: u32,
    format_raw: i32,
    out: *mut LsfgAhbImage,
) -> i32 {
    let Some(out) = out.as_mut() else {
        return K_ERR_AHB_ALLOCATE;
    };
    *out = LsfgAhbImage::empty();
    out.format = format_raw;
    let ahb_format = vk_to_ahb_format(vk::Format::from_raw(format_raw));
    if ahb_format == 0 {
        return K_ERR_AHB_ALLOCATE;
    }
    let desc = AhbDesc {
        width: w,
        height: h,
        layers: 1,
        format: ahb_format,
        usage: AHB_USAGE_GPU_SAMPLED_IMAGE | AHB_USAGE_GPU_COLOR_OUTPUT | AHB_USAGE_CPU_READ_OFTEN,
        stride: 0,
        rfu0: 0,
        rfu1: 0,
    };
    let Some(ahb) = ahb_allocate(&desc) else {
        return K_ERR_AHB_ALLOCATE;
    };
    out.ahb = ahb;
    out.owns_ahb = 1;
    let rc = wrap_ahb_in_vkimage(instance_raw, physical_raw, device_raw, ahb, &mut *out);
    if rc != K_OK {
        destroy_ahb_image_inner(instance_raw, device_raw, &mut *out);
        return rc;
    }
    out.exported_fd = try_export_opaque_fd(instance_raw, device_raw, out.memory);
    K_OK
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_ahb_import_image(
    instance_raw: u64,
    physical_raw: u64,
    device_raw: u64,
    ahb: *mut c_void,
    out: *mut LsfgAhbImage,
) -> i32 {
    let Some(out) = out.as_mut() else {
        return K_ERR_AHB_ALLOCATE;
    };
    *out = LsfgAhbImage::empty();
    if ahb.is_null() {
        return K_ERR_AHB_ALLOCATE;
    }
    out.ahb = ahb;
    out.owns_ahb = 0;
    let desc = ahb_describe(ahb);
    let fmt = ahb_to_vk_format(desc.format);
    out.format = fmt.as_raw();
    let rc = wrap_ahb_in_vkimage(instance_raw, physical_raw, device_raw, ahb, &mut *out);
    if rc != K_OK {
        destroy_ahb_image_inner(instance_raw, device_raw, &mut *out);
        return rc;
    }
    out.exported_fd = -1;
    K_OK
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_ahb_destroy_image(
    instance_raw: u64,
    device_raw: u64,
    img: *mut LsfgAhbImage,
) {
    if let Some(img) = img.as_mut() {
        destroy_ahb_image_inner(instance_raw, device_raw, img);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_mapping_roundtrip() {
        for fmt in [
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R8G8B8_UNORM,
            vk::Format::R5G6B5_UNORM_PACK16,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::A2B10G10R10_UNORM_PACK32,
        ] {
            let ahb = vk_to_ahb_format(fmt);
            assert_ne!(ahb, 0);
            assert_eq!(ahb_to_vk_format(ahb), fmt);
        }
        assert_eq!(vk_to_ahb_format(vk::Format::UNDEFINED), 0);
        assert_eq!(ahb_to_vk_format(AHB_FORMAT_R8G8B8X8_UNORM), vk::Format::R8G8B8A8_UNORM);
    }
}

// ---------------------------------------------------------------------------
// Vulkan image operations on AHB-backed VkImages (ported from
// lsfg_render_loop.cpp: initInSlotImageLayout / copyAhbImage / blitAhbImageGpu).
// ---------------------------------------------------------------------------

fn image_subresource_range_color() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn image_subresource_layers_color() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: 0,
        base_array_layer: 0,
        layer_count: 1,
    }
}

unsafe fn allocate_one_cb(
    device: &ash::Device,
    command_pool: vk::CommandPool,
) -> Option<vk::CommandBuffer> {
    let cbai = vk::CommandBufferAllocateInfo {
        command_pool,
        level: vk::CommandBufferLevel::PRIMARY,
        command_buffer_count: 1,
        ..Default::default()
    };
    let buffers = unsafe { device.allocate_command_buffers(&cbai) }.ok()?;
    buffers.first().copied()
}

pub unsafe fn init_in_slot_image_layout(
    instance_raw: u64,
    device_raw: u64,
    queue_raw: u64,
    compute_family_idx: u32,
    command_pool_raw: u64,
    image_raw: u64,
) {
    let Some(vkctx) = load_raw(instance_raw, device_raw) else {
        return;
    };
    let device = &vkctx.device;
    let command_pool = vk::CommandPool::from_raw(command_pool_raw);
    let queue = vk::Queue::from_raw(queue_raw);
    let Some(cb) = allocate_one_cb(device, command_pool) else {
        return;
    };
    let bi = vk::CommandBufferBeginInfo {
        flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
        ..Default::default()
    };
    unsafe { device.begin_command_buffer(cb, &bi) };
    let barrier = vk::ImageMemoryBarrier {
        src_access_mask: vk::AccessFlags::empty(),
        dst_access_mask: vk::AccessFlags::empty(),
        old_layout: vk::ImageLayout::UNDEFINED,
        new_layout: vk::ImageLayout::GENERAL,
        src_queue_family_index: compute_family_idx,
        dst_queue_family_index: vk::QUEUE_FAMILY_EXTERNAL,
        image: vk::Image::from_raw(image_raw),
        subresource_range: image_subresource_range_color(),
        ..Default::default()
    };
    unsafe {
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
        let _ = device.end_command_buffer(cb);
        let si = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: &cb,
            ..Default::default()
        };
        let _ = device.queue_submit(queue, &[si], vk::Fence::null());
        let _ = device.queue_wait_idle(queue);
        device.free_command_buffers(command_pool, &[cb]);
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn copy_ahb_image(
    instance_raw: u64,
    device_raw: u64,
    queue_raw: u64,
    compute_family_idx: u32,
    command_pool_raw: u64,
    src_image_raw: u64,
    src_w: u32,
    src_h: u32,
    dst_image_raw: u64,
    dst_w: u32,
    dst_h: u32,
) -> bool {
    copy_ahb_image_with_signal(
        instance_raw,
        device_raw,
        queue_raw,
        compute_family_idx,
        command_pool_raw,
        src_image_raw,
        src_w,
        src_h,
        dst_image_raw,
        dst_w,
        dst_h,
        vk::Semaphore::null(),
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn copy_ahb_image_with_signal(
    instance_raw: u64,
    device_raw: u64,
    queue_raw: u64,
    compute_family_idx: u32,
    command_pool_raw: u64,
    src_image_raw: u64,
    src_w: u32,
    src_h: u32,
    dst_image_raw: u64,
    dst_w: u32,
    dst_h: u32,
    signal_sem: vk::Semaphore,
    wait_idle: bool,
) -> bool {
    if src_image_raw == 0 || dst_image_raw == 0 {
        return false;
    }
    let Some(vkctx) = load_raw(instance_raw, device_raw) else {
        return false;
    };
    let device = &vkctx.device;
    let command_pool = vk::CommandPool::from_raw(command_pool_raw);
    let queue = vk::Queue::from_raw(queue_raw);
    let Some(cb) = allocate_one_cb(device, command_pool) else {
        return false;
    };
    let bi = vk::CommandBufferBeginInfo {
        flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
        ..Default::default()
    };
    unsafe { device.begin_command_buffer(cb, &bi) };

    let foreign = vk::QUEUE_FAMILY_EXTERNAL;
    let src_image = vk::Image::from_raw(src_image_raw);
    let dst_image = vk::Image::from_raw(dst_image_raw);
    let to_src = vk::ImageMemoryBarrier {
        src_access_mask: vk::AccessFlags::empty(),
        dst_access_mask: vk::AccessFlags::TRANSFER_READ,
        old_layout: vk::ImageLayout::UNDEFINED,
        new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        src_queue_family_index: foreign,
        dst_queue_family_index: compute_family_idx,
        image: src_image,
        subresource_range: image_subresource_range_color(),
        ..Default::default()
    };
    let to_dst = vk::ImageMemoryBarrier {
        src_access_mask: vk::AccessFlags::empty(),
        dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
        old_layout: vk::ImageLayout::GENERAL,
        new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        src_queue_family_index: foreign,
        dst_queue_family_index: compute_family_idx,
        image: dst_image,
        subresource_range: image_subresource_range_color(),
        ..Default::default()
    };
    unsafe {
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_src, to_dst],
        );
    }

    let w = src_w.min(dst_w);
    let h = src_h.min(dst_h);
    let region = vk::ImageCopy {
        src_subresource: image_subresource_layers_color(),
        src_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
        dst_subresource: image_subresource_layers_color(),
        dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
        extent: vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        },
    };
    unsafe {
        device.cmd_copy_image(
            cb,
            src_image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
    }

    let release_dst = vk::ImageMemoryBarrier {
        src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
        dst_access_mask: vk::AccessFlags::empty(),
        old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        new_layout: vk::ImageLayout::GENERAL,
        src_queue_family_index: compute_family_idx,
        dst_queue_family_index: foreign,
        image: dst_image,
        subresource_range: image_subresource_range_color(),
        ..Default::default()
    };
    let release_src = vk::ImageMemoryBarrier {
        src_access_mask: vk::AccessFlags::TRANSFER_READ,
        dst_access_mask: vk::AccessFlags::empty(),
        old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        new_layout: vk::ImageLayout::GENERAL,
        src_queue_family_index: compute_family_idx,
        dst_queue_family_index: foreign,
        image: src_image,
        subresource_range: image_subresource_range_color(),
        ..Default::default()
    };
    let host_flush = vk::MemoryBarrier {
        src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
        dst_access_mask: vk::AccessFlags::HOST_READ,
        ..Default::default()
    };
    unsafe {
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[release_dst, release_src],
        );
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[host_flush],
            &[],
            &[],
        );
        let _ = device.end_command_buffer(cb);
    }

    let signal_array: [vk::Semaphore; 1] = [signal_sem];
    let signal_count = u32::from(signal_sem != vk::Semaphore::null());
    let si = vk::SubmitInfo {
        command_buffer_count: 1,
        p_command_buffers: &cb,
        signal_semaphore_count: signal_count,
        p_signal_semaphores: if signal_count == 0 {
            ptr::null()
        } else {
            signal_array.as_ptr()
        },
        ..Default::default()
    };
    let qsr = unsafe { device.queue_submit(queue, &[si], vk::Fence::null()) };
    if qsr.is_err() {
        unsafe {
            device.free_command_buffers(command_pool, &[cb]);
        }
        return false;
    }
    unsafe {
        if wait_idle {
            let _ = device.queue_wait_idle(queue);
        }
        device.free_command_buffers(command_pool, &[cb]);
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn blit_ahb_image_gpu(
    instance_raw: u64,
    device_raw: u64,
    queue_raw: u64,
    compute_family_idx: u32,
    command_pool_raw: u64,
    src_image_raw: u64,
    src_w: u32,
    src_h: u32,
    dst_image_raw: u64,
    dst_w: u32,
    dst_h: u32,
) -> bool {
    if src_image_raw == 0 || dst_image_raw == 0 {
        return false;
    }
    let Some(vkctx) = load_raw(instance_raw, device_raw) else {
        return false;
    };
    let device = &vkctx.device;
    let command_pool = vk::CommandPool::from_raw(command_pool_raw);
    let queue = vk::Queue::from_raw(queue_raw);
    let Some(cb) = allocate_one_cb(device, command_pool) else {
        return false;
    };
    let bi = vk::CommandBufferBeginInfo {
        flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
        ..Default::default()
    };
    unsafe { device.begin_command_buffer(cb, &bi) };

    let foreign = vk::QUEUE_FAMILY_EXTERNAL;
    let src_image = vk::Image::from_raw(src_image_raw);
    let dst_image = vk::Image::from_raw(dst_image_raw);
    let to_src = vk::ImageMemoryBarrier {
        src_access_mask: vk::AccessFlags::empty(),
        dst_access_mask: vk::AccessFlags::TRANSFER_READ,
        old_layout: vk::ImageLayout::UNDEFINED,
        new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        src_queue_family_index: foreign,
        dst_queue_family_index: compute_family_idx,
        image: src_image,
        subresource_range: image_subresource_range_color(),
        ..Default::default()
    };
    let to_dst = vk::ImageMemoryBarrier {
        src_access_mask: vk::AccessFlags::empty(),
        dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
        old_layout: vk::ImageLayout::UNDEFINED,
        new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        src_queue_family_index: foreign,
        dst_queue_family_index: compute_family_idx,
        image: dst_image,
        subresource_range: image_subresource_range_color(),
        ..Default::default()
    };
    unsafe {
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_src, to_dst],
        );
    }

    let region = vk::ImageBlit {
        src_subresource: image_subresource_layers_color(),
        src_offsets: [
            vk::Offset3D { x: 0, y: 0, z: 0 },
            vk::Offset3D {
                x: src_w as i32,
                y: src_h as i32,
                z: 1,
            },
        ],
        dst_subresource: image_subresource_layers_color(),
        dst_offsets: [
            vk::Offset3D { x: 0, y: 0, z: 0 },
            vk::Offset3D {
                x: dst_w as i32,
                y: dst_h as i32,
                z: 1,
            },
        ],
    };
    unsafe {
        device.cmd_blit_image(
            cb,
            src_image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
            vk::Filter::LINEAR,
        );
    }

    let release_src = vk::ImageMemoryBarrier {
        src_access_mask: vk::AccessFlags::TRANSFER_READ,
        dst_access_mask: vk::AccessFlags::empty(),
        old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        new_layout: vk::ImageLayout::GENERAL,
        src_queue_family_index: compute_family_idx,
        dst_queue_family_index: foreign,
        image: src_image,
        subresource_range: image_subresource_range_color(),
        ..Default::default()
    };
    let release_dst = vk::ImageMemoryBarrier {
        src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
        dst_access_mask: vk::AccessFlags::MEMORY_READ,
        old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        new_layout: vk::ImageLayout::GENERAL,
        src_queue_family_index: compute_family_idx,
        dst_queue_family_index: foreign,
        image: dst_image,
        subresource_range: image_subresource_range_color(),
        ..Default::default()
    };
    unsafe {
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[release_src, release_dst],
        );
        let _ = device.end_command_buffer(cb);
    }

    let si = vk::SubmitInfo {
        command_buffer_count: 1,
        p_command_buffers: &cb,
        ..Default::default()
    };
    let ok = unsafe { device.queue_submit(queue, &[si], vk::Fence::null()) }.is_ok();
    if ok {
        unsafe {
            let _ = device.queue_wait_idle(queue);
        }
    }
    unsafe { device.free_command_buffers(command_pool, &[cb]) };
    ok
}

// New C ABI entry points -----------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn lsfg_vk_init_in_slot_image_layout(
    instance_raw: u64,
    device_raw: u64,
    queue_raw: u64,
    compute_family_idx: u32,
    command_pool_raw: u64,
    image_raw: u64,
) {
    init_in_slot_image_layout(
        instance_raw,
        device_raw,
        queue_raw,
        compute_family_idx,
        command_pool_raw,
        image_raw,
    );
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_vk_copy_image(
    instance_raw: u64,
    device_raw: u64,
    queue_raw: u64,
    compute_family_idx: u32,
    command_pool_raw: u64,
    src_image_raw: u64,
    src_w: u32,
    src_h: u32,
    dst_image_raw: u64,
    dst_w: u32,
    dst_h: u32,
) -> i32 {
    copy_ahb_image(
        instance_raw,
        device_raw,
        queue_raw,
        compute_family_idx,
        command_pool_raw,
        src_image_raw,
        src_w,
        src_h,
        dst_image_raw,
        dst_w,
        dst_h,
    ) as i32
}

/// Async variant: signals an exportable OPAQUE_FD binary semaphore on submit
/// instead of blocking the calling thread with queue_wait_idle. The caller
/// passes the returned fd as `in_sem` to `lsfg_4_0_present_context`, which
/// imports it into the framegen VkDevice (Vulkan takes ownership of the fd).
#[no_mangle]
pub unsafe extern "C" fn lsfg_vk_copy_image_async(
    instance_raw: u64,
    device_raw: u64,
    queue_raw: u64,
    compute_family_idx: u32,
    command_pool_raw: u64,
    src_image_raw: u64,
    src_w: u32,
    src_h: u32,
    dst_image_raw: u64,
    dst_w: u32,
    dst_h: u32,
    out_sem_fd: *mut i32,
) -> i32 {
    if !out_sem_fd.is_null() {
        *out_sem_fd = -1;
    }
    let Some(vkctx) = load_raw(instance_raw, device_raw) else {
        return 0;
    };
    let export_info = vk::ExportSemaphoreCreateInfo {
        handle_types: vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD,
        ..Default::default()
    };
    let sem_desc = vk::SemaphoreCreateInfo {
        p_next: &export_info as *const _ as *const c_void,
        ..Default::default()
    };
    let Ok(sem) = vkctx.device.create_semaphore(&sem_desc, None) else {
        return 0;
    };
    let ok = copy_ahb_image_with_signal(
        instance_raw,
        device_raw,
        queue_raw,
        compute_family_idx,
        command_pool_raw,
        src_image_raw,
        src_w,
        src_h,
        dst_image_raw,
        dst_w,
        dst_h,
        sem,
        false,
    );
    let fd = if ok {
        let ext = ash::khr::external_semaphore_fd::Device::new(&vkctx.instance, &vkctx.device);
        ext.get_semaphore_fd(
            &vk::SemaphoreGetFdInfoKHR {
                semaphore: sem,
                handle_type: vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD,
                ..Default::default()
            },
        )
        .unwrap_or(-1)
    } else {
        -1
    };
    vkctx.device.destroy_semaphore(sem, None);
    if fd < 0 {
        return 0;
    }
    if out_sem_fd.is_null() {
        libc::close(fd);
        return 0;
    }
    *out_sem_fd = fd;
    1
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_vk_blit_image(
    instance_raw: u64,
    device_raw: u64,
    queue_raw: u64,
    compute_family_idx: u32,
    command_pool_raw: u64,
    src_image_raw: u64,
    src_w: u32,
    src_h: u32,
    dst_image_raw: u64,
    dst_w: u32,
    dst_h: u32,
) -> i32 {
    blit_ahb_image_gpu(
        instance_raw,
        device_raw,
        queue_raw,
        compute_family_idx,
        command_pool_raw,
        src_image_raw,
        src_w,
        src_h,
        dst_image_raw,
        dst_w,
        dst_h,
    ) as i32
}
