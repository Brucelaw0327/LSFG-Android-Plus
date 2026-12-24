use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use ash::vk;

use crate::error::{CoreError, VulkanError};
use super::device::{Device, DeviceCore};

struct SemaphoreInner {
    core: Arc<DeviceCore>,
    semaphore: vk::Semaphore,
    is_timeline: bool,
}

impl Drop for SemaphoreInner {
    fn drop(&mut self) {
        unsafe { self.core.ash_device().destroy_semaphore(self.semaphore, None) };
    }
}

#[derive(Clone)]
pub struct Semaphore {
    inner: Arc<SemaphoreInner>,
}

impl Semaphore {
    pub fn new(device: &Device, initial: Option<u32>) -> Result<Self, VulkanError> {
        let core = device.core_arc();
        let type_info = vk::SemaphoreTypeCreateInfo {
            semaphore_type: vk::SemaphoreType::TIMELINE,
            initial_value: initial.unwrap_or(0) as u64,
            ..Default::default()
        };
        let desc = vk::SemaphoreCreateInfo {
            p_next: if initial.is_some() {
                &type_info as *const _ as *const c_void
            } else {
                ptr::null()
            },
            ..Default::default()
        };
        let semaphore = unsafe { core.ash_device().create_semaphore(&desc, None) }
            .map_err(|res| VulkanError::new(res, "Unable to create semaphore"))?;
        if semaphore == vk::Semaphore::null() {
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Unable to create semaphore"));
        }
        Ok(Self {
            inner: Arc::new(SemaphoreInner {
                core,
                semaphore,
                is_timeline: initial.is_some(),
            }),
        })
    }

    pub fn new_with_fd(device: &Device, fd: i32) -> Result<Self, VulkanError> {
        let core = device.core_arc();
        if !core.external_semaphore_fd {
            return Err(VulkanError::new(
                vk::Result::ERROR_EXTENSION_NOT_PRESENT,
                "VK_KHR_external_semaphore_fd is not available",
            ));
        }
        let export_info = vk::ExportSemaphoreCreateInfo {
            handle_types: vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD,
            ..Default::default()
        };
        let desc = vk::SemaphoreCreateInfo {
            p_next: &export_info as *const _ as *const c_void,
            ..Default::default()
        };
        let semaphore = unsafe { core.ash_device().create_semaphore(&desc, None) }
            .map_err(|res| VulkanError::new(res, "Unable to create semaphore"))?;
        if semaphore == vk::Semaphore::null() {
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Unable to create semaphore"));
        }

        let ext = ash::khr::external_semaphore_fd::Device::new(
            core.ash_instance(),
            core.ash_device(),
        );
        let import_info = vk::ImportSemaphoreFdInfoKHR {
            semaphore,
            handle_type: vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD,
            fd,
            ..Default::default()
        };
        if let Err(res) = unsafe { ext.import_semaphore_fd(&import_info) } {
            unsafe { core.ash_device().destroy_semaphore(semaphore, None) };
            return Err(VulkanError::new(res, "Unable to import semaphore from fd"));
        }
        Ok(Self {
            inner: Arc::new(SemaphoreInner {
                core,
                semaphore,
                is_timeline: false,
            }),
        })
    }

    pub fn signal(&self, value: u64) -> Result<(), CoreError> {
        if !self.inner.is_timeline {
            return Err(CoreError::Logic("Invalid timeline semaphore"));
        }
        let info = vk::SemaphoreSignalInfo {
            semaphore: self.handle(),
            value,
            ..Default::default()
        };
        unsafe { self.inner.core.ash_device().signal_semaphore(&info) }
            .map_err(|res| VulkanError::new(res, "Unable to signal semaphore").into())
    }

    pub fn wait(&self, value: u64, timeout: u64) -> Result<bool, CoreError> {
        if !self.inner.is_timeline {
            return Err(CoreError::Logic("Invalid timeline semaphore"));
        }
        let semaphores = [self.handle()];
        let values = [value];
        let info = vk::SemaphoreWaitInfo {
            semaphore_count: 1,
            p_semaphores: semaphores.as_ptr(),
            p_values: values.as_ptr(),
            ..Default::default()
        };
        match unsafe { self.inner.core.ash_device().wait_semaphores(&info, timeout) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(res) => Err(VulkanError::new(res, "Unable to wait for semaphore").into()),
        }
    }

    pub fn handle(&self) -> vk::Semaphore {
        self.inner.semaphore
    }
}
