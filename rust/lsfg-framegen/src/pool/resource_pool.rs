use std::collections::HashMap;
use std::sync::Mutex;

use ash::vk;

use crate::core::{Buffer, Device, Sampler};
use crate::error::VulkanError;
use super::{buffer_cache_key, sampler_cache_key, ConstantBuffer};

/// Resource cache per Vulkan device, mirroring Pool::ResourcePool.
pub struct ResourcePool {
    is_hdr: bool,
    flow_scale: f32,
    buffers: Mutex<HashMap<u64, Buffer>>,
    samplers: Mutex<HashMap<u64, Sampler>>,
}

impl ResourcePool {
    pub fn new(is_hdr: bool, flow_scale: f32) -> Self {
        Self {
            is_hdr,
            flow_scale,
            buffers: Mutex::new(HashMap::new()),
            samplers: Mutex::new(HashMap::new()),
        }
    }

    pub fn get_buffer(
        &self,
        device: &Device,
        timestamp: f32,
        first_iter: bool,
        first_iter_s: bool,
    ) -> Result<Buffer, VulkanError> {
        let hash = buffer_cache_key(timestamp, first_iter, first_iter_s);
        if let Some(buffer) = self.buffers.lock().unwrap().get(&hash) {
            return Ok(buffer.clone());
        }
        let data = ConstantBuffer::new(
            self.is_hdr,
            self.flow_scale,
            timestamp,
            first_iter,
            first_iter_s,
        )
        .to_bytes();
        let buffer = Buffer::new(device, &data, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
        self.buffers
            .lock()
            .unwrap()
            .insert(hash, buffer.clone());
        Ok(buffer)
    }

    pub fn get_sampler(
        &self,
        device: &Device,
        sampler_type: vk::SamplerAddressMode,
        compare: vk::CompareOp,
        is_white: bool,
    ) -> Result<Sampler, VulkanError> {
        let hash = sampler_cache_key(sampler_type.as_raw() as u32, compare.as_raw() as u32, is_white);
        if let Some(sampler) = self.samplers.lock().unwrap().get(&hash) {
            return Ok(sampler.clone());
        }
        let sampler = Sampler::new(device, sampler_type, compare, is_white)?;
        self.samplers
            .lock()
            .unwrap()
            .insert(hash, sampler.clone());
        Ok(sampler)
    }
}
