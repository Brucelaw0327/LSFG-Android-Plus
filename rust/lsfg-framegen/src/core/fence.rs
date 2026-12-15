use std::sync::Arc;

use ash::vk;

use crate::error::VulkanError;
use super::device::{Device, DeviceCore};

struct FenceInner {
    core: Arc<DeviceCore>,
    fence: vk::Fence,
}

impl Drop for FenceInner {
    fn drop(&mut self) {
        unsafe { self.core.ash_device().destroy_fence(self.fence, None) };
    }
}

#[derive(Clone)]
pub struct Fence {
    inner: Arc<FenceInner>,
}

impl Fence {
    pub fn new(device: &Device) -> Result<Self, VulkanError> {
        let core = device.core_arc();
        let desc = vk::FenceCreateInfo::default();
        let fence = unsafe { core.ash_device().create_fence(&desc, None) }
            .map_err(|res| VulkanError::new(res, "Unable to create fence"))?;
        if fence == vk::Fence::null() {
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Unable to create fence"));
        }
        Ok(Self {
            inner: Arc::new(FenceInner { core, fence }),
        })
    }

    pub fn reset(&self) -> Result<(), VulkanError> {
        let fences = [self.handle()];
        unsafe { self.inner.core.ash_device().reset_fences(&fences) }
            .map_err(|res| VulkanError::new(res, "Unable to reset fence"))
    }

    pub fn wait(&self, timeout: u64) -> Result<bool, VulkanError> {
        let fences = [self.handle()];
        match unsafe {
            self.inner
                .core
                .ash_device()
                .wait_for_fences(&fences, true, timeout)
        } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(res) => Err(VulkanError::new(res, "Unable to wait for fence")),
        }
    }

    pub fn handle(&self) -> vk::Fence {
        self.inner.fence
    }
}
