use std::sync::Arc;

use ash::vk;

use crate::error::VulkanError;
use super::device::{Device, DeviceCore};

struct BufferInner {
    core: Arc<DeviceCore>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: usize,
}

impl Drop for BufferInner {
    fn drop(&mut self) {
        unsafe {
            self.core.ash_device().destroy_buffer(self.buffer, None);
            self.core.ash_device().free_memory(self.memory, None);
        }
    }
}

#[derive(Clone)]
pub struct Buffer {
    inner: Arc<BufferInner>,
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

impl Buffer {
    pub fn new(device: &Device, data: &[u8], usage: vk::BufferUsageFlags) -> Result<Self, VulkanError> {
        let core = device.core_arc();
        let dev = core.ash_device();
        let size = data.len();
        let desc = vk::BufferCreateInfo {
            size: size as u64,
            usage,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            ..Default::default()
        };
        let buffer = unsafe { dev.create_buffer(&desc, None) }
            .map_err(|res| VulkanError::new(res, "Failed to create Vulkan buffer"))?;
        if buffer == vk::Buffer::null() {
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Failed to create Vulkan buffer"));
        }
        let mem_reqs = unsafe { dev.get_buffer_memory_requirements(buffer) };
        let required = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(mem_type) = find_memory_type(&core, mem_reqs.memory_type_bits, required) else {
            unsafe { dev.destroy_buffer(buffer, None) };
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Unable to find memory type for buffer"));
        };
        let alloc_info = vk::MemoryAllocateInfo {
            allocation_size: mem_reqs.size,
            memory_type_index: mem_type,
            ..Default::default()
        };
        let memory = match unsafe { dev.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(res) => {
                unsafe { dev.destroy_buffer(buffer, None) };
                return Err(VulkanError::new(res, "Failed to allocate memory for Vulkan buffer"));
            }
        };
        if memory == vk::DeviceMemory::null() {
            unsafe { dev.destroy_buffer(buffer, None) };
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Failed to allocate memory for Vulkan buffer"));
        }
        if let Err(res) = unsafe { dev.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                dev.free_memory(memory, None);
                dev.destroy_buffer(buffer, None);
            }
            return Err(VulkanError::new(res, "Failed to bind memory to Vulkan buffer"));
        }
        if size > 0 {
            let mapped = match unsafe { dev.map_memory(memory, 0, size as u64, vk::MemoryMapFlags::default()) } {
                Ok(p) if !p.is_null() => p,
                Ok(_) => {
                    unsafe {
                        dev.free_memory(memory, None);
                        dev.destroy_buffer(buffer, None);
                    }
                    return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Failed to map memory for Vulkan buffer"));
                }
                Err(res) => {
                    unsafe {
                        dev.free_memory(memory, None);
                        dev.destroy_buffer(buffer, None);
                    }
                    return Err(VulkanError::new(res, "Failed to map memory for Vulkan buffer"));
                }
            };
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), mapped as *mut u8, size);
                dev.unmap_memory(memory);
            }
        }
        Ok(Self {
            inner: Arc::new(BufferInner { core, buffer, memory, size }),
        })
    }

    pub fn handle(&self) -> vk::Buffer {
        self.inner.buffer
    }

    pub fn get_size(&self) -> usize {
        self.inner.size
    }
}
