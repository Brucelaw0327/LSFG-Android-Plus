use ash::vk;

use crate::common::BarrierBuilder;
use crate::core::{Buffer, CommandBuffer, DescriptorSet, Image, Pipeline, Sampler, ShaderModule};
use crate::error::CoreError;
use crate::vulkan::Vulkan;
use super::default_image;

pub struct Beta {
    shader_modules: Vec<ShaderModule>,
    pipelines: Vec<Pipeline>,
    samplers: Vec<Sampler>,
    buffer: Buffer,
    first_descriptor_sets: Vec<DescriptorSet>,
    descriptor_sets: Vec<DescriptorSet>,
    in_imgs: Vec<Vec<Image>>,
    temp_imgs1: Vec<Image>,
    temp_imgs2: Vec<Image>,
    out_imgs: Vec<Image>,
}

impl Beta {
    pub fn new(vk: &Vulkan, in_imgs: Vec<Vec<Image>>) -> Result<Self, CoreError> {
        let shader_modules = vec![
            vk.shaders.get_shader(
                &vk.device,
                "p_beta[0]",
                &[
                    (1, vk::DescriptorType::SAMPLER),
                    (6, vk::DescriptorType::SAMPLED_IMAGE),
                    (2, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
            vk.shaders.get_shader(
                &vk.device,
                "p_beta[1]",
                &[
                    (1, vk::DescriptorType::SAMPLER),
                    (2, vk::DescriptorType::SAMPLED_IMAGE),
                    (2, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
            vk.shaders.get_shader(
                &vk.device,
                "p_beta[2]",
                &[
                    (1, vk::DescriptorType::SAMPLER),
                    (2, vk::DescriptorType::SAMPLED_IMAGE),
                    (2, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
            vk.shaders.get_shader(
                &vk.device,
                "p_beta[3]",
                &[
                    (1, vk::DescriptorType::SAMPLER),
                    (2, vk::DescriptorType::SAMPLED_IMAGE),
                    (2, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
            vk.shaders.get_shader(
                &vk.device,
                "p_beta[4]",
                &[
                    (1, vk::DescriptorType::UNIFORM_BUFFER),
                    (1, vk::DescriptorType::SAMPLER),
                    (2, vk::DescriptorType::SAMPLED_IMAGE),
                    (6, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
        ];
        let pipelines = vec![
            vk.shaders.get_pipeline(&vk.device, "p_beta[0]")?,
            vk.shaders.get_pipeline(&vk.device, "p_beta[1]")?,
            vk.shaders.get_pipeline(&vk.device, "p_beta[2]")?,
            vk.shaders.get_pipeline(&vk.device, "p_beta[3]")?,
            vk.shaders.get_pipeline(&vk.device, "p_beta[4]")?,
        ];
        let samplers = vec![
            vk.resources.get_sampler(
                &vk.device,
                vk::SamplerAddressMode::CLAMP_TO_BORDER,
                vk::CompareOp::NEVER,
                false,
            )?,
            vk.resources.get_sampler(
                &vk.device,
                vk::SamplerAddressMode::CLAMP_TO_BORDER,
                vk::CompareOp::NEVER,
                true,
            )?,
        ];
        let mut first_descriptor_sets = Vec::with_capacity(3);
        for _ in 0..3 {
            first_descriptor_sets.push(DescriptorSet::new(
                &vk.device,
                &vk.descriptor_pool,
                &shader_modules[0],
            )?);
        }
        let mut descriptor_sets = Vec::with_capacity(4);
        for i in 0..4 {
            descriptor_sets.push(DescriptorSet::new(
                &vk.device,
                &vk.descriptor_pool,
                &shader_modules[i + 1],
            )?);
        }
        let buffer = vk.resources.get_buffer(&vk.device, 0.5, false, false)?;

        let extent = in_imgs[0][0].get_extent();
        let mut temp_imgs1 = Vec::with_capacity(2);
        let mut temp_imgs2 = Vec::with_capacity(2);
        for _ in 0..2 {
            temp_imgs1.push(default_image(vk, extent)?);
            temp_imgs2.push(default_image(vk, extent)?);
        }
        let mut out_imgs = Vec::with_capacity(6);
        for i in 0..6 {
            out_imgs.push(Image::new(
                &vk.device,
                vk::Extent2D {
                    width: extent.width >> i,
                    height: extent.height >> i,
                },
                vk::Format::R8_UNORM,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::COLOR,
            )?);
        }

        for i in 0..3 {
            first_descriptor_sets[i]
                .update(&vk.device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[1])
                .add_images(vk::DescriptorType::SAMPLED_IMAGE, &in_imgs[(i + 1) % 3])
                .add_images(vk::DescriptorType::SAMPLED_IMAGE, &in_imgs[(i + 2) % 3])
                .add_images(vk::DescriptorType::SAMPLED_IMAGE, &in_imgs[i % 3])
                .add_images(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1)
                .build();
        }
        descriptor_sets[0]
            .update(&vk.device)
            .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
            .add_images(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1)
            .add_images(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs2)
            .build();
        descriptor_sets[1]
            .update(&vk.device)
            .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
            .add_images(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs2)
            .add_images(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1)
            .build();
        descriptor_sets[2]
            .update(&vk.device)
            .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
            .add_images(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1)
            .add_images(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs2)
            .build();
        descriptor_sets[3]
            .update(&vk.device)
            .add_buffer(vk::DescriptorType::UNIFORM_BUFFER, &buffer)
            .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
            .add_images(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs2)
            .add_images(vk::DescriptorType::STORAGE_IMAGE, &out_imgs)
            .build();

        Ok(Self {
            shader_modules,
            pipelines,
            samplers,
            buffer,
            first_descriptor_sets,
            descriptor_sets,
            in_imgs,
            temp_imgs1,
            temp_imgs2,
            out_imgs,
        })
    }

    pub fn dispatch(&self, buf: &CommandBuffer, frame_count: u64) -> Result<(), CoreError> {
        let extent = self.temp_imgs1[0].get_extent();
        let mut threads_x = (extent.width + 7) >> 3;
        let mut threads_y = (extent.height + 7) >> 3;

        let mut b = BarrierBuilder::new(buf);
        b.add_w2r_many(&self.in_imgs[0])
            .add_w2r_many(&self.in_imgs[1])
            .add_w2r_many(&self.in_imgs[2])
            .add_r2w_many(&self.temp_imgs1)
            .build();
        self.pipelines[0].bind(buf);
        self.first_descriptor_sets[(frame_count % 3) as usize].bind(buf, &self.pipelines[0]);
        buf.dispatch(threads_x, threads_y, 1)?;

        let mut b = BarrierBuilder::new(buf);
        b.add_w2r_many(&self.temp_imgs1).add_r2w_many(&self.temp_imgs2).build();
        self.pipelines[1].bind(buf);
        self.descriptor_sets[0].bind(buf, &self.pipelines[1]);
        buf.dispatch(threads_x, threads_y, 1)?;

        let mut b = BarrierBuilder::new(buf);
        b.add_w2r_many(&self.temp_imgs2).add_r2w_many(&self.temp_imgs1).build();
        self.pipelines[2].bind(buf);
        self.descriptor_sets[1].bind(buf, &self.pipelines[2]);
        buf.dispatch(threads_x, threads_y, 1)?;

        let mut b = BarrierBuilder::new(buf);
        b.add_w2r_many(&self.temp_imgs1).add_r2w_many(&self.temp_imgs2).build();
        self.pipelines[3].bind(buf);
        self.descriptor_sets[2].bind(buf, &self.pipelines[3]);
        buf.dispatch(threads_x, threads_y, 1)?;

        threads_x = (extent.width + 31) >> 5;
        threads_y = (extent.height + 31) >> 5;
        let mut b = BarrierBuilder::new(buf);
        b.add_w2r_many(&self.temp_imgs2).add_r2w_many(&self.out_imgs).build();
        self.pipelines[4].bind(buf);
        self.descriptor_sets[3].bind(buf, &self.pipelines[4]);
        buf.dispatch(threads_x, threads_y, 1)?;
        Ok(())
    }

    pub fn get_out_images(&self) -> &Vec<Image> {
        &self.out_imgs
    }
}