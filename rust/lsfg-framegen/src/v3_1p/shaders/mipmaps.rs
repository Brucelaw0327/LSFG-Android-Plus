use ash::vk;

use crate::common::BarrierBuilder;
use crate::core::{CommandBuffer, DescriptorSet, Image, Pipeline, Sampler, ShaderModule};
use crate::error::CoreError;
use crate::vulkan::Vulkan;
use super::default_image;

pub struct Mipmaps {
    shader_module: ShaderModule,
    pipeline: Pipeline,
    buffer: crate::core::Buffer,
    sampler: Sampler,
    descriptor_sets: Vec<DescriptorSet>,
    in_img_0: Image,
    in_img_1: Image,
    out_imgs: Vec<Image>,
}

impl Mipmaps {
    pub fn new(vk: &Vulkan, in_img_0: Image, in_img_1: Image) -> Result<Self, CoreError> {
        let shader_module = vk.shaders.get_shader(
            &vk.device,
            "p_mipmaps",
            &[
                (1, vk::DescriptorType::UNIFORM_BUFFER),
                (1, vk::DescriptorType::SAMPLER),
                (1, vk::DescriptorType::SAMPLED_IMAGE),
                (7, vk::DescriptorType::STORAGE_IMAGE),
            ],
        )?;
        let pipeline = vk.shaders.get_pipeline(&vk.device, "p_mipmaps")?;
        let buffer = vk.resources.get_buffer(&vk.device, 0.0, false, false)?;
        let sampler = vk.resources.get_sampler(
            &vk.device,
            vk::SamplerAddressMode::CLAMP_TO_BORDER,
            vk::CompareOp::NEVER,
            false,
        )?;
        let mut descriptor_sets = Vec::with_capacity(2);
        for _ in 0..2 {
            descriptor_sets.push(DescriptorSet::new(
                &vk.device,
                &vk.descriptor_pool,
                &shader_module,
            )?);
        }

        let in_extent = in_img_0.get_extent();
        let flow_extent = vk::Extent2D {
            width: (in_extent.width as f32 / vk.flow_scale) as u32,
            height: (in_extent.height as f32 / vk.flow_scale) as u32,
        };
        let mut out_imgs = Vec::with_capacity(7);
        for i in 0..7 {
            out_imgs.push(default_image(
                vk,
                vk::Extent2D {
                    width: flow_extent.width >> i,
                    height: flow_extent.height >> i,
                },
            )?);
        }

        for fc in 0..2usize {
            let sampled = if fc % 2 == 0 { &in_img_0 } else { &in_img_1 };
            descriptor_sets[fc]
                .update(&vk.device)
                .add_buffer(vk::DescriptorType::UNIFORM_BUFFER, &buffer)
                .add_sampler(vk::DescriptorType::SAMPLER, &sampler)
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, sampled)
                .add_images(vk::DescriptorType::STORAGE_IMAGE, &out_imgs)
                .build();
        }

        Ok(Self {
            shader_module,
            pipeline,
            buffer,
            sampler,
            descriptor_sets,
            in_img_0,
            in_img_1,
            out_imgs,
        })
    }

    pub fn dispatch(&self, buf: &CommandBuffer, frame_count: u64) -> Result<(), CoreError> {
        let flow_extent = self.out_imgs[0].get_extent();
        let threads_x = (flow_extent.width + 63) >> 6;
        let threads_y = (flow_extent.height + 63) >> 6;

        let mut b = BarrierBuilder::new(buf);
        b.add_w2r(if frame_count % 2 == 0 { &self.in_img_0 } else { &self.in_img_1 })
            .add_r2w_many(&self.out_imgs)
            .build();

        self.pipeline.bind(buf);
        self.descriptor_sets[(frame_count % 2) as usize].bind(buf, &self.pipeline);
        buf.dispatch(threads_x, threads_y, 1)
    }

    pub fn get_out_images(&self) -> &Vec<Image> {
        &self.out_imgs
    }
}