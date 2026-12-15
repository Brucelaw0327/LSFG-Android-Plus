use std::sync::Arc;

use ash::vk;

use crate::error::VulkanError;
use super::device::{Device, DeviceCore};

struct DescriptorPoolInner {
    core: Arc<DeviceCore>,
    pool: vk::DescriptorPool,
}

impl Drop for DescriptorPoolInner {
    fn drop(&mut self) {
        unsafe { self.core.ash_device().destroy_descriptor_pool(self.pool, None) };
    }
}

#[derive(Clone)]
pub struct DescriptorPool {
    inner: Arc<DescriptorPoolInner>,
}

impl DescriptorPool {
    pub fn new(device: &Device) -> Result<Self, VulkanError> {
        let core = device.core_arc();
        let pools = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: 4096 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 4096 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 4096 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: 4096 },
        ];
        let desc = vk::DescriptorPoolCreateInfo {
            flags: vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET,
            max_sets: 16384,
            pool_size_count: pools.len() as u32,
            p_pool_sizes: pools.as_ptr(),
            ..Default::default()
        };
        let pool = unsafe { core.ash_device().create_descriptor_pool(&desc, None) }
            .map_err(|res| VulkanError::new(res, "Unable to create descriptor pool"))?;
        if pool == vk::DescriptorPool::null() {
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Unable to create descriptor pool"));
        }
        Ok(Self {
            inner: Arc::new(DescriptorPoolInner { core, pool }),
        })
    }

    pub fn handle(&self) -> vk::DescriptorPool {
        self.inner.pool
    }
}
