use std::sync::Arc;

use ash::vk;

use crate::error::VulkanError;
use super::device::{Device, DeviceCore};
use super::{CommandBuffer, ShaderModule};

struct PipelineInner {
    core: Arc<DeviceCore>,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
}

impl Drop for PipelineInner {
    fn drop(&mut self) {
        unsafe {
            let dev = self.core.ash_device();
            dev.destroy_pipeline(self.pipeline, None);
            dev.destroy_pipeline_layout(self.layout, None);
        }
    }
}

#[derive(Clone)]
pub struct Pipeline {
    inner: Arc<PipelineInner>,
}

impl Pipeline {
    pub fn new(device: &Device, shader: &ShaderModule) -> Result<Self, VulkanError> {
        let core = device.core_arc();
        let dev = core.ash_device();

        let shader_layout = shader.get_layout();
        let layout_desc = vk::PipelineLayoutCreateInfo {
            set_layout_count: 1,
            p_set_layouts: &shader_layout,
            ..Default::default()
        };
        let layout = unsafe { dev.create_pipeline_layout(&layout_desc, None) }
            .map_err(|res| VulkanError::new(res, "Failed to create pipeline layout"))?;
        if layout == vk::PipelineLayout::null() {
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Failed to create pipeline layout"));
        }

        let stage_info = vk::PipelineShaderStageCreateInfo {
            stage: vk::ShaderStageFlags::COMPUTE,
            module: shader.handle(),
            p_name: c"main".as_ptr(),
            ..Default::default()
        };
        let pipeline_desc = vk::ComputePipelineCreateInfo {
            stage: stage_info,
            layout,
            ..Default::default()
        };
        let result = unsafe {
            dev.create_compute_pipelines(device.cache(), &[pipeline_desc], None)
        };
        let pipeline = match result {
            Ok(pipelines) if !pipelines.is_empty() && pipelines[0] != vk::Pipeline::null() => pipelines[0],
            Ok(_) => {
                unsafe { dev.destroy_pipeline_layout(layout, None) };
                return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Failed to create compute pipeline"));
            }
            Err((_, res)) => {
                unsafe { dev.destroy_pipeline_layout(layout, None) };
                return Err(VulkanError::new(res, "Failed to create compute pipeline"));
            }
        };
        Ok(Self {
            inner: Arc::new(PipelineInner {
                core,
                pipeline,
                layout,
            }),
        })
    }

    pub fn bind(&self, command_buffer: &CommandBuffer) {
        unsafe {
            self.inner.core.ash_device().cmd_bind_pipeline(
                command_buffer.handle(),
                vk::PipelineBindPoint::COMPUTE,
                self.inner.pipeline,
            );
        }
    }

    pub fn handle(&self) -> vk::Pipeline {
        self.inner.pipeline
    }

    pub fn get_layout(&self) -> vk::PipelineLayout {
        self.inner.layout
    }
}
