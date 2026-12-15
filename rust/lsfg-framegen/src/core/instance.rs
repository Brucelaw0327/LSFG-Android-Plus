use ash::vk;
use ash::{Entry, Instance as AshInstance};
use std::sync::Arc;

use crate::error::VulkanError;

struct InstanceInner {
    instance: AshInstance,
    #[allow(dead_code)]
    entry: Entry,
}

impl Drop for InstanceInner {
    fn drop(&mut self) {
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// Wrapper around a Vulkan instance, mirroring LSFG::Core::Instance.
#[derive(Clone)]
pub struct Instance {
    inner: Arc<InstanceInner>,
}

impl Instance {
    pub fn new() -> Result<Self, VulkanError> {
        let entry = unsafe { Entry::load() }.map_err(|e| {
            VulkanError::new(
                vk::Result::ERROR_INCOMPATIBLE_DRIVER,
                format!("Failed to load Vulkan library: {e}"),
            )
        })?;

        let app_info = vk::ApplicationInfo {
            p_application_name: c"lsfg-vk-base".as_ptr(),
            application_version: vk::make_api_version(0, 0, 0, 1),
            p_engine_name: c"lsfg-vk-base".as_ptr(),
            engine_version: vk::make_api_version(0, 0, 0, 1),
            api_version: vk::API_VERSION_1_3,
            ..Default::default()
        };
        let create_info = vk::InstanceCreateInfo {
            p_application_info: &app_info,
            ..Default::default()
        };

        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|res| VulkanError::new(res, "Failed to create Vulkan instance"))?;
        Ok(Self {
            inner: Arc::new(InstanceInner { instance, entry }),
        })
    }

    pub fn handle(&self) -> vk::Instance {
        self.inner.instance.handle()
    }

    pub fn entry(&self) -> &Entry {
        &self.inner.entry
    }

    pub fn ash_instance(&self) -> &AshInstance {
        &self.inner.instance
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_creation_smoke() {
        if unsafe { Entry::load() }.is_err() {
            return;
        }
        let inst = Instance::new().expect("instance creation failed");
        assert_ne!(inst.handle(), vk::Instance::null());
    }
}
