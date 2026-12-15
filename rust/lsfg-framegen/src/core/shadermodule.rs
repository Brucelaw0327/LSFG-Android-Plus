use std::sync::Arc;

use ash::vk;

use crate::error::VulkanError;
use super::device::{Device, DeviceCore};

struct ShaderModuleInner {
    core: Arc<DeviceCore>,
    shader_module: vk::ShaderModule,
    descriptor_set_layout: vk::DescriptorSetLayout,
}

impl Drop for ShaderModuleInner {
    fn drop(&mut self) {
        unsafe {
            let dev = self.core.ash_device();
            dev.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            dev.destroy_shader_module(self.shader_module, None);
        }
    }
}

#[derive(Clone)]
pub struct ShaderModule {
    inner: Arc<ShaderModuleInner>,
}

impl ShaderModule {
    pub fn new(
        device: &Device,
        code: &[u8],
        descriptor_types: &[(usize, vk::DescriptorType)],
    ) -> Result<Self, VulkanError> {
        let core = device.core_arc();
        let dev = core.ash_device();

        let create_info = vk::ShaderModuleCreateInfo {
            code_size: code.len(),
            p_code: code.as_ptr() as *const u32,
            ..Default::default()
        };
        let shader_module = unsafe { dev.create_shader_module(&create_info, None) }
            .map_err(|res| VulkanError::new(res, "Failed to create shader module"))?;
        if shader_module == vk::ShaderModule::null() {
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Failed to create shader module"));
        }

        let mut bindings = Vec::new();
        let mut bind_idx: u32 = 0;
        for &(count, descriptor_type) in descriptor_types {
            for _ in 0..count {
                bindings.push(vk::DescriptorSetLayoutBinding {
                    binding: bind_idx,
                    descriptor_type,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                    ..Default::default()
                });
                bind_idx += 1;
            }
        }
        let layout_desc = vk::DescriptorSetLayoutCreateInfo {
            binding_count: bindings.len() as u32,
            p_bindings: bindings.as_ptr(),
            ..Default::default()
        };
        let descriptor_set_layout = match unsafe { dev.create_descriptor_set_layout(&layout_desc, None) } {
            Ok(layout) if layout != vk::DescriptorSetLayout::null() => layout,
            Ok(_) => {
                unsafe { dev.destroy_shader_module(shader_module, None) };
                return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Failed to create descriptor set layout"));
            }
            Err(res) => {
                unsafe { dev.destroy_shader_module(shader_module, None) };
                return Err(VulkanError::new(res, "Failed to create descriptor set layout"));
            }
        };
        Ok(Self {
            inner: Arc::new(ShaderModuleInner {
                core,
                shader_module,
                descriptor_set_layout,
            }),
        })
    }

    pub fn handle(&self) -> vk::ShaderModule {
        self.inner.shader_module
    }

    pub fn get_layout(&self) -> vk::DescriptorSetLayout {
        self.inner.descriptor_set_layout
    }
}
