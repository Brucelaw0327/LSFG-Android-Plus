use std::sync::Arc;

use ash::vk;

use crate::error::VulkanError;
use super::device::{Device, DeviceCore};

struct SamplerInner {
    core: Arc<DeviceCore>,
    sampler: vk::Sampler,
}

impl Drop for SamplerInner {
    fn drop(&mut self) {
        unsafe { self.core.ash_device().destroy_sampler(self.sampler, None) };
    }
}

#[derive(Clone)]
pub struct Sampler {
    inner: Arc<SamplerInner>,
}

impl Sampler {
    pub fn new(
        device: &Device,
        mode: vk::SamplerAddressMode,
        compare: vk::CompareOp,
        is_white: bool,
    ) -> Result<Self, VulkanError> {
        let core = device.core_arc();
        let desc = vk::SamplerCreateInfo {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            address_mode_u: mode,
            address_mode_v: mode,
            address_mode_w: mode,
            compare_op: compare,
            max_lod: vk::LOD_CLAMP_NONE,
            border_color: if is_white {
                vk::BorderColor::FLOAT_OPAQUE_WHITE
            } else {
                vk::BorderColor::FLOAT_TRANSPARENT_BLACK
            },
            ..Default::default()
        };
        let sampler = unsafe { core.ash_device().create_sampler(&desc, None) }
            .map_err(|res| VulkanError::new(res, "Unable to create sampler"))?;
        if sampler == vk::Sampler::null() {
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Unable to create sampler"));
        }
        Ok(Self {
            inner: Arc::new(SamplerInner { core, sampler }),
        })
    }

    pub fn handle(&self) -> vk::Sampler {
        self.inner.sampler
    }
}
