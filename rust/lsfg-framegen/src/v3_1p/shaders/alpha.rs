use ash::vk;

use crate::common::BarrierBuilder;
use crate::core::{CommandBuffer, DescriptorSet, Image, Pipeline, Sampler, ShaderModule};
use crate::error::CoreError;
use crate::vulkan::Vulkan;
use super::default_image;

pub struct Alpha {
    shader_modules: Vec<ShaderModule>,
    pipelines: Vec<Pipeline>,
    sampler: Sampler,
    descriptor_sets: Vec<DescriptorSet>,
    last_descriptor_sets: Vec<DescriptorSet>,
    in_img: Image,
    temp_img1: Image,
    temp_img2: Image,
    temp_imgs3: Vec<Image>,
    out_imgs: Vec<Vec<Image>>,
}

impl Alpha {
    pub fn new(vk: &Vulkan, in_img: Image) -> Result<Self, CoreError> {
        let shader_modules = vec![
            vk.shaders.get_shader(
                &vk.device,
                "p_alpha[0]",
                &[
                    (1, vk::DescriptorType::SAMPLER),
                    (1, vk::DescriptorType::SAMPLED_IMAGE),
                    (1, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
            vk.shaders.get_shader(
                &vk.device,
                "p_alpha[1]",
                &[
                    (1, vk::DescriptorType::SAMPLER),
                    (1, vk::DescriptorType::SAMPLED_IMAGE),
                    (1, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
            vk.shaders.get_shader(
                &vk.device,
                "p_alpha[2]",
                &[
                    (1, vk::DescriptorType::SAMPLER),
                    (1, vk::DescriptorType::SAMPLED_IMAGE),
                    (2, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
            vk.shaders.get_shader(
                &vk.device,
                "p_alpha[3]",
                &[
                    (1, vk::DescriptorType::SAMPLER),
                    (2, vk::DescriptorType::SAMPLED_IMAGE),
                    (2, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
        ];
        let pipelines = vec![
            vk.shaders.get_pipeline(&vk.device, "p_alpha[0]")?,
            vk.shaders.get_pipeline(&vk.device, "p_alpha[1]")?,
            vk.shaders.get_pipeline(&vk.device, "p_alpha[2]")?,
            vk.shaders.get_pipeline(&vk.device, "p_alpha[3]")?,
        ];
        let sampler = vk.resources.get_sampler(
            &vk.device,
            vk::SamplerAddressMode::CLAMP_TO_BORDER,
            vk::CompareOp::NEVER,
            false,
        )?;
        let mut descriptor_sets = Vec::with_capacity(3);
        for i in 0..3 {
            descriptor_sets.push(DescriptorSet::new(
                &vk.device,
                &vk.descriptor_pool,
                &shader_modules[i],
            )?);
        }
        let mut last_descriptor_sets = Vec::with_capacity(3);
        for _ in 0..3 {
            last_descriptor_sets.push(DescriptorSet::new(
                &vk.device,
                &vk.descriptor_pool,
                &shader_modules[3],
            )?);
        }

        let extent = in_img.get_extent();
        let half_extent = vk::Extent2D {
            width: (extent.width + 1) >> 1,
            height: (extent.height + 1) >> 1,
        };
        let temp_img1 = default_image(vk, half_extent)?;
        let temp_img2 = default_image(vk, half_extent)?;
        let quarter_extent = vk::Extent2D {
            width: (half_extent.width + 1) >> 1,
            height: (half_extent.height + 1) >> 1,
        };
        let mut temp_imgs3 = Vec::with_capacity(2);
        let mut out_imgs: Vec<Vec<Image>> = (0..3).map(|_| Vec::with_capacity(2)).collect();
        for _ in 0..2 {
            temp_imgs3.push(default_image(vk, quarter_extent)?);
            for j in 0..3 {
                out_imgs[j].push(default_image(vk, quarter_extent)?);
            }
        }

        descriptor_sets[0]
            .update(&vk.device)
            .add_sampler(vk::DescriptorType::SAMPLER, &sampler)
            .add_image(vk::DescriptorType::SAMPLED_IMAGE, &in_img)
            .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_img1)
            .build();
        descriptor_sets[1]
            .update(&vk.device)
            .add_sampler(vk::DescriptorType::SAMPLER, &sampler)
            .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_img1)
            .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_img2)
            .build();
        descriptor_sets[2]
            .update(&vk.device)
            .add_sampler(vk::DescriptorType::SAMPLER, &sampler)
            .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_img2)
            .add_images(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs3)
            .build();
        for i in 0..3 {
            last_descriptor_sets[i]
                .update(&vk.device)
                .add_sampler(vk::DescriptorType::SAMPLER, &sampler)
                .add_images(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs3)
                .add_images(vk::DescriptorType::STORAGE_IMAGE, &out_imgs[i])
                .build();
        }

        Ok(Self {
            shader_modules,
            pipelines,
            sampler,
            descriptor_sets,
            last_descriptor_sets,
            in_img,
            temp_img1,
            temp_img2,
            temp_imgs3,
            out_imgs,
        })
    }

    pub fn dispatch(&self, buf: &CommandBuffer, frame_count: u64) -> Result<(), CoreError> {
        let half_extent = self.temp_img1.get_extent();
        let mut threads_x = (half_extent.width + 7) >> 3;
        let mut threads_y = (half_extent.height + 7) >> 3;

        let mut b = BarrierBuilder::new(buf);
        b.add_w2r(&self.in_img).add_r2w(&self.temp_img1).build();
        self.pipelines[0].bind(buf);
        self.descriptor_sets[0].bind(buf, &self.pipelines[0]);
        buf.dispatch(threads_x, threads_y, 1)?;

        let mut b = BarrierBuilder::new(buf);
        b.add_w2r(&self.temp_img1).add_r2w(&self.temp_img2).build();
        self.pipelines[1].bind(buf);
        self.descriptor_sets[1].bind(buf, &self.pipelines[1]);
        buf.dispatch(threads_x, threads_y, 1)?;

        let quarter_extent = self.temp_imgs3[0].get_extent();
        threads_x = (quarter_extent.width + 7) >> 3;
        threads_y = (quarter_extent.height + 7) >> 3;
        let mut b = BarrierBuilder::new(buf);
        b.add_w2r(&self.temp_img2).add_r2w_many(&self.temp_imgs3).build();
        self.pipelines[2].bind(buf);
        self.descriptor_sets[2].bind(buf, &self.pipelines[2]);
        buf.dispatch(threads_x, threads_y, 1)?;

        let out_idx = (frame_count % 3) as usize;
        let mut b = BarrierBuilder::new(buf);
        b.add_w2r_many(&self.temp_imgs3).add_r2w_many(&self.out_imgs[out_idx]).build();
        self.pipelines[3].bind(buf);
        self.last_descriptor_sets[out_idx].bind(buf, &self.pipelines[3]);
        buf.dispatch(threads_x, threads_y, 1)?;
        Ok(())
    }

    pub fn get_out_images(&self) -> &Vec<Vec<Image>> {
        &self.out_imgs
    }
}
