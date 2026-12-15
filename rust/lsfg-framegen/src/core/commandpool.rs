use std::sync::Arc;

use ash::vk;

use crate::error::VulkanError;
use super::device::{Device, DeviceCore};

struct CommandPoolInner {
    core: Arc<DeviceCore>,
    pool: vk::CommandPool,
}

impl Drop for CommandPoolInner {
    fn drop(&mut self) {
        unsafe { self.core.ash_device().destroy_command_pool(self.pool, None) };
    }
}

#[derive(Clone)]
pub struct CommandPool {
    inner: Arc<CommandPoolInner>,
}

impl CommandPool {
    pub fn new(device: &Device) -> Result<Self, VulkanError> {
        let core = device.core_arc();
        let desc = vk::CommandPoolCreateInfo {
            queue_family_index: core.compute_family_idx,
            ..Default::default()
        };
        let pool = unsafe { core.ash_device().create_command_pool(&desc, None) }
            .map_err(|res| VulkanError::new(res, "Unable to create command pool"))?;
        if pool == vk::CommandPool::null() {
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Unable to create command pool"));
        }
        Ok(Self {
            inner: Arc::new(CommandPoolInner { core, pool }),
        })
    }

    pub fn handle(&self) -> vk::CommandPool {
        self.inner.pool
    }
}
