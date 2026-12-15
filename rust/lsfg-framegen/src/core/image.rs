use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;

use ash::vk;

use crate::error::VulkanError;
use super::device::{Device, DeviceCore};

struct ImageInner {
    core: Arc<DeviceCore>,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    layout: AtomicI32,
    extent: vk::Extent2D,
    format: vk::Format,
    aspect_flags: vk::ImageAspectFlags,
    external_shared: bool,
}

impl Drop for ImageInner {
    fn drop(&mut self) {
        unsafe {
            self.core.ash_device().destroy_image_view(self.view, None);
            self.core.ash_device().destroy_image(self.image, None);
            self.core.ash_device().free_memory(self.memory, None);
        }
    }
}

#[derive(Clone)]
pub struct Image {
    inner: Arc<ImageInner>,
}

fn find_memory_type(core: &DeviceCore, type_bits: u32, required: vk::MemoryPropertyFlags) -> Option<u32> {
    let props = unsafe {
        core.ash_instance()
            .get_physical_device_memory_properties(core.physical_device)
    };
    for i in 0..props.memory_type_count.min(32) {
        let bit = 1u32.checked_shl(i).unwrap_or(0);
        if (type_bits & bit) != 0
            && (props.memory_types[i as usize].property_flags & required).as_raw() != 0
        {
            return Some(i);
        }
    }
    None
}

#[cfg(target_os = "android")]
fn find_memory_type_any(core: &DeviceCore, type_bits: u32) -> Option<u32> {
    let props = unsafe {
        core.ash_instance()
            .get_physical_device_memory_properties(core.physical_device)
    };
    for i in 0..props.memory_type_count.min(32) {
        let bit = 1u32.checked_shl(i).unwrap_or(0);
        if (type_bits & bit) != 0 {
            return Some(i);
        }
    }
    None
}

fn create_view(
    core: &DeviceCore,
    image: vk::Image,
    format: vk::Format,
    aspect_flags: vk::ImageAspectFlags,
) -> Result<vk::ImageView, VulkanError> {
    let view_desc = vk::ImageViewCreateInfo {
        image,
        view_type: vk::ImageViewType::TYPE_2D,
        format,
        components: vk::ComponentMapping {
            r: vk::ComponentSwizzle::IDENTITY,
            g: vk::ComponentSwizzle::IDENTITY,
            b: vk::ComponentSwizzle::IDENTITY,
            a: vk::ComponentSwizzle::IDENTITY,
        },
        subresource_range: vk::ImageSubresourceRange {
            aspect_mask: aspect_flags,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        },
        ..Default::default()
    };
    unsafe { core.ash_device().create_image_view(&view_desc, None) }.map_err(|res| {
        VulkanError::new(res, "Failed to create image view")
    })
}

impl Image {
    pub fn new(
        device: &Device,
        extent: vk::Extent2D,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect_flags: vk::ImageAspectFlags,
    ) -> Result<Self, VulkanError> {
        let core = device.core_arc();
        let dev = core.ash_device();
        let desc = vk::ImageCreateInfo {
            image_type: vk::ImageType::TYPE_2D,
            format,
            extent: vk::Extent3D { width: extent.width, height: extent.height, depth: 1 },
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            ..Default::default()
        };
        let image = unsafe { dev.create_image(&desc, None) }
            .map_err(|res| VulkanError::new(res, "Failed to create Vulkan image"))?;
        if image == vk::Image::null() {
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Failed to create Vulkan image"));
        }
        let mem_reqs = unsafe { dev.get_image_memory_requirements(image) };
        let Some(mem_type) = find_memory_type(&core, mem_reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL) else {
            unsafe { dev.destroy_image(image, None) };
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Unable to find memory type for image"));
        };
        let alloc_info = vk::MemoryAllocateInfo {
            allocation_size: mem_reqs.size,
            memory_type_index: mem_type,
            ..Default::default()
        };
        let memory = match unsafe { dev.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(res) => {
                let usage_raw = usage.as_raw();
                let desc_msg = format!(
                    "Failed to allocate memory for Vulkan image (extent={}x{}, format={:?}, usage=0x{:x}, size={}, mem_type={})",
                    extent.width, extent.height, format, usage_raw, mem_reqs.size, mem_type
                );
                unsafe { dev.destroy_image(image, None) };
                return Err(VulkanError::new(res, desc_msg));
            }
        };
        if memory == vk::DeviceMemory::null() {
            unsafe { dev.destroy_image(image, None) };
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Failed to allocate memory for Vulkan image"));
        }
        if let Err(res) = unsafe { dev.bind_image_memory(image, memory, 0) } {
            unsafe {
                dev.free_memory(memory, None);
                dev.destroy_image(image, None);
            }
            return Err(VulkanError::new(res, "Failed to bind memory to Vulkan image"));
        }
        let view = match create_view(&core, image, format, aspect_flags) {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    dev.free_memory(memory, None);
                    dev.destroy_image(image, None);
                }
                return Err(e);
            }
        };
        Ok(Self {
            inner: Arc::new(ImageInner {
                core,
                image,
                memory,
                view,
                layout: AtomicI32::new(vk::ImageLayout::UNDEFINED.as_raw()),
                extent,
                format,
                aspect_flags,
                external_shared: false,
            }),
        })
    }

    pub fn new_with_fd(
        device: &Device,
        extent: vk::Extent2D,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect_flags: vk::ImageAspectFlags,
        fd: i32,
    ) -> Result<Self, VulkanError> {
        let core = device.core_arc();
        let dev = core.ash_device();
        let external_info = vk::ExternalMemoryImageCreateInfo {
            handle_types: vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
            ..Default::default()
        };
        let desc = vk::ImageCreateInfo {
            p_next: &external_info as *const _ as *const c_void,
            image_type: vk::ImageType::TYPE_2D,
            format,
            extent: vk::Extent3D { width: extent.width, height: extent.height, depth: 1 },
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            ..Default::default()
        };
        let image = unsafe { dev.create_image(&desc, None) }
            .map_err(|res| VulkanError::new(res, "Failed to create Vulkan image"))?;
        if image == vk::Image::null() {
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Failed to create Vulkan image"));
        }
        let mem_reqs = unsafe { dev.get_image_memory_requirements(image) };
        let Some(mem_type) = find_memory_type(&core, mem_reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL) else {
            unsafe { dev.destroy_image(image, None) };
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Unable to find memory type for image"));
        };
        let dedicated_info = vk::MemoryDedicatedAllocateInfo {
            image,
            ..Default::default()
        };
        let import_info = vk::ImportMemoryFdInfoKHR {
            p_next: &dedicated_info as *const _ as *const c_void,
            handle_type: vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
            fd,
            ..Default::default()
        };
        let alloc_info = vk::MemoryAllocateInfo {
            p_next: if fd == -1 {
                ptr::null()
            } else {
                &import_info as *const _ as *const c_void
            },
            allocation_size: mem_reqs.size,
            memory_type_index: mem_type,
            ..Default::default()
        };
        let memory = match unsafe { dev.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(res) => {
                let usage_raw = usage.as_raw();
                let desc_msg = format!(
                    "Failed to allocate memory for Vulkan image (extent={}x{}, format={:?}, usage=0x{:x}, size={}, mem_type={})",
                    extent.width, extent.height, format, usage_raw, mem_reqs.size, mem_type
                );
                unsafe { dev.destroy_image(image, None) };
                return Err(VulkanError::new(res, desc_msg));
            }
        };
        if memory == vk::DeviceMemory::null() {
            unsafe { dev.destroy_image(image, None) };
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Failed to allocate memory for Vulkan image"));
        }
        if let Err(res) = unsafe { dev.bind_image_memory(image, memory, 0) } {
            unsafe {
                dev.free_memory(memory, None);
                dev.destroy_image(image, None);
            }
            return Err(VulkanError::new(res, "Failed to bind memory to Vulkan image"));
        }
        let view = match create_view(&core, image, format, aspect_flags) {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    dev.free_memory(memory, None);
                    dev.destroy_image(image, None);
                }
                return Err(e);
            }
        };
        Ok(Self {
            inner: Arc::new(ImageInner {
                core,
                image,
                memory,
                view,
                layout: AtomicI32::new(vk::ImageLayout::UNDEFINED.as_raw()),
                extent,
                format,
                aspect_flags,
                external_shared: false,
            }),
        })
    }

    #[cfg(target_os = "android")]
    pub fn new_with_ahb(
        device: &Device,
        extent: vk::Extent2D,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect_flags: vk::ImageAspectFlags,
        ahb: *mut vk::AHardwareBuffer,
    ) -> Result<Self, VulkanError> {
        if ahb.is_null() {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                "AHB is null",
            ));
        }
        let core = device.core_arc();
        let dev = core.ash_device();
        let ext = ash::android::external_memory_android_hardware_buffer::Device::new(
            core.ash_instance(),
            dev,
        );
        let mut fmt_props = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
        let mut ahb_props = vk::AndroidHardwareBufferPropertiesANDROID::default();
        ahb_props.p_next = &mut fmt_props as *mut _ as *mut c_void;
        unsafe { ext.get_android_hardware_buffer_properties(ahb, &mut ahb_props) }
            .map_err(|res| {
                VulkanError::new(res, "vkGetAndroidHardwareBufferPropertiesANDROID failed")
            })?;

        let external_info = vk::ExternalMemoryImageCreateInfo {
            handle_types: vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID,
            ..Default::default()
        };
        let desc = vk::ImageCreateInfo {
            p_next: &external_info as *const _ as *const c_void,
            image_type: vk::ImageType::TYPE_2D,
            format,
            extent: vk::Extent3D { width: extent.width, height: extent.height, depth: 1 },
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            tiling: vk::ImageTiling::OPTIMAL,
            usage,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            initial_layout: vk::ImageLayout::UNDEFINED,
            ..Default::default()
        };
        let image = unsafe { dev.create_image(&desc, None) }
            .map_err(|res| VulkanError::new(res, "Failed to create Vulkan image (AHB)"))?;
        if image == vk::Image::null() {
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Failed to create Vulkan image (AHB)"));
        }
        let Some(mem_type) = find_memory_type_any(&core, ahb_props.memory_type_bits) else {
            unsafe { dev.destroy_image(image, None) };
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "No memory type for AHB import"));
        };
        let dedicated = vk::MemoryDedicatedAllocateInfo {
            image,
            ..Default::default()
        };
        let import_info = vk::ImportAndroidHardwareBufferInfoANDROID {
            p_next: &dedicated as *const _ as *const c_void,
            buffer: ahb,
            ..Default::default()
        };
        let alloc_info = vk::MemoryAllocateInfo {
            p_next: &import_info as *const _ as *const c_void,
            allocation_size: ahb_props.allocation_size,
            memory_type_index: mem_type,
            ..Default::default()
        };
        let memory = match unsafe { dev.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(res) => {
                unsafe { dev.destroy_image(image, None) };
                return Err(VulkanError::new(res, "Failed to import AHB into VkDeviceMemory"));
            }
        };
        if memory == vk::DeviceMemory::null() {
            unsafe { dev.destroy_image(image, None) };
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Failed to import AHB into VkDeviceMemory"));
        }
        if let Err(res) = unsafe { dev.bind_image_memory(image, memory, 0) } {
            unsafe {
                dev.free_memory(memory, None);
                dev.destroy_image(image, None);
            }
            return Err(VulkanError::new(res, "Failed to bind AHB memory"));
        }
        let view = match create_view(&core, image, format, aspect_flags) {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    dev.free_memory(memory, None);
                    dev.destroy_image(image, None);
                }
                return Err(e);
            }
        };
        Ok(Self {
            inner: Arc::new(ImageInner {
                core,
                image,
                memory,
                view,
                layout: AtomicI32::new(vk::ImageLayout::GENERAL.as_raw()),
                extent,
                format,
                aspect_flags,
                external_shared: true,
            }),
        })
    }

    pub fn handle(&self) -> vk::Image {
        self.inner.image
    }

    pub fn get_memory(&self) -> vk::DeviceMemory {
        self.inner.memory
    }

    pub fn get_view(&self) -> vk::ImageView {
        self.inner.view
    }

    pub fn get_extent(&self) -> vk::Extent2D {
        self.inner.extent
    }

    pub fn get_format(&self) -> vk::Format {
        self.inner.format
    }

    pub fn get_aspect_flags(&self) -> vk::ImageAspectFlags {
        self.inner.aspect_flags
    }

    pub fn is_external_shared(&self) -> bool {
        self.inner.external_shared
    }

    pub fn set_layout(&self, layout: vk::ImageLayout) {
        self.inner.layout.store(layout.as_raw(), Ordering::SeqCst);
    }

    pub fn get_layout(&self) -> vk::ImageLayout {
        vk::ImageLayout::from_raw(self.inner.layout.load(Ordering::SeqCst))
    }
}