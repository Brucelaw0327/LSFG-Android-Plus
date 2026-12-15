//! LSFG 3.1P performance variant compute shader chains.

#![allow(dead_code)]

pub mod alpha;
pub mod beta;
pub mod delta;
pub mod gamma;
pub mod generate;
pub mod mipmaps;

pub use alpha::Alpha;
pub use beta::Beta;
pub use delta::Delta;
pub use gamma::Gamma;
pub use generate::Generate;
pub use mipmaps::Mipmaps;

use ash::vk;
use crate::core::Image;
use crate::error::VulkanError;

pub(crate) fn default_image(vk: &crate::vulkan::Vulkan, extent: vk::Extent2D) -> Result<Image, VulkanError> {
    Image::new(
        &vk.device,
        extent,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        vk::ImageAspectFlags::COLOR,
    )
}
