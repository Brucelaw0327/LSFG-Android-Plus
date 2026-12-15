use std::ptr;
use std::sync::Arc;

use ash::vk;

use crate::error::VulkanError;
use super::device::{Device, DeviceCore};
use super::{Buffer, CommandBuffer, DescriptorPool, Image, Pipeline, Sampler, ShaderModule};

struct DescriptorSetInner {
    core: Arc<DeviceCore>,
    pool: DescriptorPool,
    descriptor_set: vk::DescriptorSet,
}

impl Drop for DescriptorSetInner {
    fn drop(&mut self) {
        unsafe {
            let _ = self
                .core
                .ash_device()
                .free_descriptor_sets(self.pool.handle(), &[self.descriptor_set]);
        }
    }
}

#[derive(Clone)]
pub struct DescriptorSet {
    inner: Arc<DescriptorSetInner>,
}

impl DescriptorSet {
    pub fn new(
        device: &Device,
        pool: &DescriptorPool,
        shader_module: &ShaderModule,
    ) -> Result<Self, VulkanError> {
        let core = device.core_arc();
        let layout = shader_module.get_layout();
        let desc = vk::DescriptorSetAllocateInfo {
            descriptor_pool: pool.handle(),
            descriptor_set_count: 1,
            p_set_layouts: &layout,
            ..Default::default()
        };
        let sets = unsafe { core.ash_device().allocate_descriptor_sets(&desc) }
            .map_err(|res| VulkanError::new(res, "Unable to allocate descriptor set"))?;
        let Some(descriptor_set) = sets.first().copied() else {
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Unable to allocate descriptor set"));
        };
        if descriptor_set == vk::DescriptorSet::null() {
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Unable to allocate descriptor set"));
        }
        Ok(Self {
            inner: Arc::new(DescriptorSetInner {
                core,
                pool: pool.clone(),
                descriptor_set,
            }),
        })
    }

    pub fn update<'a>(&'a self, device: &'a Device) -> DescriptorSetUpdateBuilder<'a> {
        DescriptorSetUpdateBuilder {
            descriptor_set: self,
            device,
            entries: Vec::new(),
        }
    }

    pub fn bind(&self, command_buffer: &CommandBuffer, pipeline: &Pipeline) {
        let set = self.handle();
        unsafe {
            self.inner.core.ash_device().cmd_bind_descriptor_sets(
                command_buffer.handle(),
                vk::PipelineBindPoint::COMPUTE,
                pipeline.get_layout(),
                0,
                &[set],
                &[],
            );
        }
    }

    pub fn handle(&self) -> vk::DescriptorSet {
        self.inner.descriptor_set
    }
}

enum Entry {
    Image { view: vk::ImageView, layout: vk::ImageLayout },
    Sampler(vk::Sampler),
    Buffer { buffer: vk::Buffer, range: u64 },
    EmptyImage,
}

pub struct DescriptorSetUpdateBuilder<'a> {
    descriptor_set: &'a DescriptorSet,
    device: &'a Device,
    entries: Vec<(vk::DescriptorType, Entry)>,
}

impl<'a> DescriptorSetUpdateBuilder<'a> {
    pub fn add_image(mut self, ty: vk::DescriptorType, image: &Image) -> Self {
        self.entries.push((
            ty,
            Entry::Image {
                view: image.get_view(),
                layout: vk::ImageLayout::GENERAL,
            },
        ));
        self
    }

    pub fn add_images(mut self, ty: vk::DescriptorType, images: &[Image]) -> Self {
        for image in images {
            self = self.add_image(ty, image);
        }
        self
    }

    pub fn add_sampler(mut self, ty: vk::DescriptorType, sampler: &Sampler) -> Self {
        self.entries.push((ty, Entry::Sampler(sampler.handle())));
        self
    }

    pub fn add_samplers(mut self, ty: vk::DescriptorType, samplers: &[Sampler]) -> Self {
        for sampler in samplers {
            self = self.add_sampler(ty, sampler);
        }
        self
    }

    pub fn add_buffer(mut self, ty: vk::DescriptorType, buffer: &Buffer) -> Self {
        self.entries.push((
            ty,
            Entry::Buffer {
                buffer: buffer.handle(),
                range: buffer.get_size() as u64,
            },
        ));
        self
    }

    pub fn add_buffers(mut self, ty: vk::DescriptorType, buffers: &[Buffer]) -> Self {
        for buffer in buffers {
            self = self.add_buffer(ty, buffer);
        }
        self
    }

    pub fn add_empty(mut self, ty: vk::DescriptorType) -> Self {
        if !self.device.supports_null_descriptor() {
            let fallback = self
                .device
                .get_fallback_descriptor_image()
                .expect("fallback descriptor image missing");
            return self.add_image(ty, fallback);
        }
        self.entries.push((ty, Entry::EmptyImage));
        self
    }

    pub fn add_optional_image(self, ty: vk::DescriptorType, image: Option<&Image>) -> Self {
        match image {
            Some(img) => self.add_image(ty, img),
            None => self.add_empty(ty),
        }
    }

    pub fn add_optional_sampler(
        self,
        ty: vk::DescriptorType,
        sampler: Option<&Sampler>,
    ) -> Self {
        match sampler {
            Some(s) => self.add_sampler(ty, s),
            None => self.add_empty(ty),
        }
    }

    pub fn add_optional_buffer(
        self,
        ty: vk::DescriptorType,
        buffer: Option<&Buffer>,
    ) -> Self {
        match buffer {
            Some(b) => self.add_buffer(ty, b),
            None => self.add_empty(ty),
        }
    }

    pub fn build(self) {
        let n = self.entries.len();
        let mut image_infos = vec![vk::DescriptorImageInfo::default(); n];
        let mut buffer_infos = vec![vk::DescriptorBufferInfo::default(); n];
        let mut writes = Vec::with_capacity(n);

        for (i, (ty, entry)) in self.entries.iter().enumerate() {
            let (use_image, use_buffer) = match entry {
                Entry::Image { view, layout } => {
                    image_infos[i] = vk::DescriptorImageInfo {
                        sampler: vk::Sampler::null(),
                        image_view: *view,
                        image_layout: *layout,
                    };
                    (true, false)
                }
                Entry::Sampler(sampler) => {
                    image_infos[i] = vk::DescriptorImageInfo {
                        sampler: *sampler,
                        image_view: vk::ImageView::null(),
                        image_layout: vk::ImageLayout::UNDEFINED,
                    };
                    (true, false)
                }
                Entry::Buffer { buffer, range } => {
                    buffer_infos[i] = vk::DescriptorBufferInfo {
                        buffer: *buffer,
                        offset: 0,
                        range: *range,
                    };
                    (false, true)
                }
                Entry::EmptyImage => {
                    image_infos[i] = vk::DescriptorImageInfo {
                        sampler: vk::Sampler::null(),
                        image_view: vk::ImageView::null(),
                        image_layout: vk::ImageLayout::UNDEFINED,
                    };
                    (true, false)
                }
            };
            writes.push(vk::WriteDescriptorSet {
                dst_set: self.descriptor_set.handle(),
                dst_binding: i as u32,
                descriptor_count: 1,
                descriptor_type: *ty,
                p_image_info: if use_image {
                    &image_infos[i] as *const _
                } else {
                    ptr::null()
                },
                p_buffer_info: if use_buffer {
                    &buffer_infos[i] as *const _
                } else {
                    ptr::null()
                },
                ..Default::default()
            });
        }

        unsafe {
            self.device
                .ash_device()
                .update_descriptor_sets(&writes, &[]);
        }
    }
}
