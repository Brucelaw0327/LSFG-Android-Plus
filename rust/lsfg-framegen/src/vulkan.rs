//! The aggregated Vulkan framegen state, mirroring LSFG::Vulkan in
//! common/utils.hpp.

use crate::core::{CommandPool, DescriptorPool, Device};
use crate::error::VulkanError;
use crate::pool::{ResourcePool, ShaderPool};

pub struct Vulkan {
    pub device: Device,
    pub command_pool: CommandPool,
    pub descriptor_pool: DescriptorPool,
    pub generation_count: u64,
    pub flow_scale: f32,
    pub is_hdr: bool,
    pub shaders: ShaderPool,
    pub resources: ResourcePool,
}

impl Vulkan {
    pub fn new(
        device: Device,
        generation_count: u64,
        flow_scale: f32,
        is_hdr: bool,
        loader: impl Fn(&str) -> Vec<u8> + Send + Sync + 'static,
    ) -> Result<Self, VulkanError> {
        let command_pool = CommandPool::new(&device)?;
        let descriptor_pool = DescriptorPool::new(&device)?;
        Ok(Self {
            device,
            command_pool,
            descriptor_pool,
            generation_count,
            flow_scale,
            is_hdr,
            shaders: ShaderPool::new(loader),
            resources: ResourcePool::new(is_hdr, flow_scale),
        })
    }
}
