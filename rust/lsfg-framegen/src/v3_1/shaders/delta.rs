use ash::vk;

use crate::common::BarrierBuilder;
use crate::core::{Buffer, CommandBuffer, DescriptorSet, Image, Pipeline, Sampler, ShaderModule};
use crate::error::CoreError;
use crate::vulkan::Vulkan;
use super::default_image;

struct DeltaPass {
    buffer: Buffer,
    first_descriptor_sets: Vec<DescriptorSet>,
    descriptor_sets: Vec<DescriptorSet>,
    sixth_descriptor_sets: Vec<DescriptorSet>,
}

pub struct Delta {
    shader_modules: Vec<ShaderModule>,
    pipelines: Vec<Pipeline>,
    samplers: Vec<Sampler>,
    passes: Vec<DeltaPass>,
    in_imgs1: Vec<Vec<Image>>,
    in_img2: Image,
    opt_img1: Option<Image>,
    opt_img2: Option<Image>,
    opt_img3: Option<Image>,
    temp_imgs1: Vec<Image>,
    temp_imgs2: Vec<Image>,
    out_img1: Image,
    out_img2: Image,
}

impl Delta {
    pub fn new(
        vk: &Vulkan,
        in_imgs1: Vec<Vec<Image>>,
        in_img2: Image,
        opt_img1: Option<Image>,
        opt_img2: Option<Image>,
        opt_img3: Option<Image>,
    ) -> Result<Self, CoreError> {
        let shader_modules = vec![
            vk.shaders.get_shader(
                &vk.device,
                "delta[0]",
                &[
                    (1, vk::DescriptorType::UNIFORM_BUFFER),
                    (2, vk::DescriptorType::SAMPLER),
                    (9, vk::DescriptorType::SAMPLED_IMAGE),
                    (3, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
            vk.shaders.get_shader(
                &vk.device,
                "delta[1]",
                &[
                    (1, vk::DescriptorType::SAMPLER),
                    (3, vk::DescriptorType::SAMPLED_IMAGE),
                    (4, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
            vk.shaders.get_shader(
                &vk.device,
                "delta[2]",
                &[
                    (1, vk::DescriptorType::SAMPLER),
                    (4, vk::DescriptorType::SAMPLED_IMAGE),
                    (4, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
            vk.shaders.get_shader(
                &vk.device,
                "delta[3]",
                &[
                    (1, vk::DescriptorType::SAMPLER),
                    (4, vk::DescriptorType::SAMPLED_IMAGE),
                    (4, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
            vk.shaders.get_shader(
                &vk.device,
                "delta[4]",
                &[
                    (1, vk::DescriptorType::UNIFORM_BUFFER),
                    (2, vk::DescriptorType::SAMPLER),
                    (6, vk::DescriptorType::SAMPLED_IMAGE),
                    (1, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
            vk.shaders.get_shader(
                &vk.device,
                "delta[5]",
                &[
                    (1, vk::DescriptorType::UNIFORM_BUFFER),
                    (2, vk::DescriptorType::SAMPLER),
                    (10, vk::DescriptorType::SAMPLED_IMAGE),
                    (2, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
            vk.shaders.get_shader(
                &vk.device,
                "delta[6]",
                &[
                    (1, vk::DescriptorType::SAMPLER),
                    (2, vk::DescriptorType::SAMPLED_IMAGE),
                    (2, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
            vk.shaders.get_shader(
                &vk.device,
                "delta[7]",
                &[
                    (1, vk::DescriptorType::SAMPLER),
                    (2, vk::DescriptorType::SAMPLED_IMAGE),
                    (2, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
            vk.shaders.get_shader(
                &vk.device,
                "delta[8]",
                &[
                    (1, vk::DescriptorType::SAMPLER),
                    (2, vk::DescriptorType::SAMPLED_IMAGE),
                    (2, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
            vk.shaders.get_shader(
                &vk.device,
                "delta[9]",
                &[
                    (1, vk::DescriptorType::UNIFORM_BUFFER),
                    (2, vk::DescriptorType::SAMPLER),
                    (3, vk::DescriptorType::SAMPLED_IMAGE),
                    (1, vk::DescriptorType::STORAGE_IMAGE),
                ],
            )?,
        ];
        let pipelines = vec![
            vk.shaders.get_pipeline(&vk.device, "delta[0]")?,
            vk.shaders.get_pipeline(&vk.device, "delta[1]")?,
            vk.shaders.get_pipeline(&vk.device, "delta[2]")?,
            vk.shaders.get_pipeline(&vk.device, "delta[3]")?,
            vk.shaders.get_pipeline(&vk.device, "delta[4]")?,
            vk.shaders.get_pipeline(&vk.device, "delta[5]")?,
            vk.shaders.get_pipeline(&vk.device, "delta[6]")?,
            vk.shaders.get_pipeline(&vk.device, "delta[7]")?,
            vk.shaders.get_pipeline(&vk.device, "delta[8]")?,
            vk.shaders.get_pipeline(&vk.device, "delta[9]")?,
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
            vk.resources.get_sampler(
                &vk.device,
                vk::SamplerAddressMode::CLAMP_TO_EDGE,
                vk::CompareOp::ALWAYS,
                false,
            )?,
        ];

        let extent = in_imgs1[0][0].get_extent();
        let mut temp_imgs1 = Vec::with_capacity(4);
        let mut temp_imgs2 = Vec::with_capacity(4);
        for _ in 0..4 {
            temp_imgs1.push(default_image(vk, extent)?);
            temp_imgs2.push(default_image(vk, extent)?);
        }
        let out_img1 = Image::new(
            &vk.device,
            extent,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        )?;
        let out_img2 = Image::new(
            &vk.device,
            extent,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        )?;

        let mut passes = Vec::with_capacity(vk.generation_count as usize);
        for pass_idx in 0..vk.generation_count {
            let buffer = vk.resources.get_buffer(
                &vk.device,
                (pass_idx + 1) as f32 / (vk.generation_count + 1) as f32,
                false,
                opt_img1.is_none(),
            )?;
            let mut first_descriptor_sets = Vec::with_capacity(3);
            for i in 0..3usize {
                let set = DescriptorSet::new(&vk.device, &vk.descriptor_pool, &shader_modules[0])?;
                set.update(&vk.device)
                    .add_buffer(vk::DescriptorType::UNIFORM_BUFFER, &buffer)
                    .add_sampler(vk::DescriptorType::SAMPLER, &samplers[1])
                    .add_sampler(vk::DescriptorType::SAMPLER, &samplers[2])
                    .add_images(vk::DescriptorType::SAMPLED_IMAGE, &in_imgs1[(i + 2) % 3])
                    .add_images(vk::DescriptorType::SAMPLED_IMAGE, &in_imgs1[i % 3])
                    .add_optional_image(vk::DescriptorType::SAMPLED_IMAGE, opt_img1.as_ref())
                    .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1[0])
                    .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1[1])
                    .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1[2])
                    .build();
                first_descriptor_sets.push(set);
            }
            let mut descriptor_sets = Vec::with_capacity(8);

            let set = DescriptorSet::new(&vk.device, &vk.descriptor_pool, &shader_modules[1])?;
            set.update(&vk.device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1[0])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1[1])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1[2])
                .add_images(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs2)
                .build();
            descriptor_sets.push(set);

            let set = DescriptorSet::new(&vk.device, &vk.descriptor_pool, &shader_modules[2])?;
            set.update(&vk.device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_images(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs2)
                .add_images(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1)
                .build();
            descriptor_sets.push(set);

            let set = DescriptorSet::new(&vk.device, &vk.descriptor_pool, &shader_modules[3])?;
            set.update(&vk.device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_images(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1)
                .add_images(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs2)
                .build();
            descriptor_sets.push(set);

            let set = DescriptorSet::new(&vk.device, &vk.descriptor_pool, &shader_modules[4])?;
            set.update(&vk.device)
                .add_buffer(vk::DescriptorType::UNIFORM_BUFFER, &buffer)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[2])
                .add_images(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs2)
                .add_optional_image(vk::DescriptorType::SAMPLED_IMAGE, opt_img1.as_ref())
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &in_img2)
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &out_img1)
                .build();
            descriptor_sets.push(set);

            let mut sixth_descriptor_sets = Vec::with_capacity(3);
            for i in 0..3usize {
                let set = DescriptorSet::new(&vk.device, &vk.descriptor_pool, &shader_modules[5])?;
                set.update(&vk.device)
                    .add_buffer(vk::DescriptorType::UNIFORM_BUFFER, &buffer)
                    .add_sampler(vk::DescriptorType::SAMPLER, &samplers[1])
                    .add_sampler(vk::DescriptorType::SAMPLER, &samplers[2])
                    .add_images(vk::DescriptorType::SAMPLED_IMAGE, &in_imgs1[(i + 2) % 3])
                    .add_images(vk::DescriptorType::SAMPLED_IMAGE, &in_imgs1[i % 3])
                    .add_optional_image(vk::DescriptorType::SAMPLED_IMAGE, opt_img1.as_ref())
                    .add_optional_image(vk::DescriptorType::SAMPLED_IMAGE, opt_img2.as_ref())
                    .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs2[0])
                    .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs2[1])
                    .build();
                sixth_descriptor_sets.push(set);
            }

            let set = DescriptorSet::new(&vk.device, &vk.descriptor_pool, &shader_modules[6])?;
            set.update(&vk.device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs2[0])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs2[1])
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1[0])
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1[1])
                .build();
            descriptor_sets.push(set);

            let set = DescriptorSet::new(&vk.device, &vk.descriptor_pool, &shader_modules[7])?;
            set.update(&vk.device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1[0])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1[1])
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs2[0])
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs2[1])
                .build();
            descriptor_sets.push(set);

            let set = DescriptorSet::new(&vk.device, &vk.descriptor_pool, &shader_modules[8])?;
            set.update(&vk.device)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs2[0])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs2[1])
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1[0])
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &temp_imgs1[1])
                .build();
            descriptor_sets.push(set);

            let set = DescriptorSet::new(&vk.device, &vk.descriptor_pool, &shader_modules[9])?;
            set.update(&vk.device)
                .add_buffer(vk::DescriptorType::UNIFORM_BUFFER, &buffer)
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[0])
                .add_sampler(vk::DescriptorType::SAMPLER, &samplers[2])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1[0])
                .add_image(vk::DescriptorType::SAMPLED_IMAGE, &temp_imgs1[1])
                .add_optional_image(vk::DescriptorType::SAMPLED_IMAGE, opt_img3.as_ref())
                .add_image(vk::DescriptorType::STORAGE_IMAGE, &out_img2)
                .build();
            descriptor_sets.push(set);

            passes.push(DeltaPass {
                buffer,
                first_descriptor_sets,
                descriptor_sets,
                sixth_descriptor_sets,
            });
        }

        Ok(Self {
            shader_modules,
            pipelines,
            samplers,
            passes,
            in_imgs1,
            in_img2,
            opt_img1,
            opt_img2,
            opt_img3,
            temp_imgs1,
            temp_imgs2,
            out_img1,
            out_img2,
        })
    }

    pub fn dispatch(&self, buf: &CommandBuffer, frame_count: u64, pass_idx: u64) -> Result<(), CoreError> {
        let pass = &self.passes[pass_idx as usize];
        let extent = self.temp_imgs1[0].get_extent();
        let threads_x = (extent.width + 7) >> 3;
        let threads_y = (extent.height + 7) >> 3;
        let fc2 = ((frame_count + 2) % 3) as usize;
        let fc0 = (frame_count % 3) as usize;

        // first
        let mut b = BarrierBuilder::new(buf);
        b.add_w2r_many(&self.in_imgs1[fc2])
            .add_w2r_many(&self.in_imgs1[fc0])
            .add_optional_w2r(self.opt_img1.as_ref())
            .add_r2w(&self.temp_imgs1[0])
            .add_r2w(&self.temp_imgs1[1])
            .add_r2w(&self.temp_imgs1[2])
            .build();
        self.pipelines[0].bind(buf);
        pass.first_descriptor_sets[fc0].bind(buf, &self.pipelines[0]);
        buf.dispatch(threads_x, threads_y, 1)?;

        // second
        let mut b = BarrierBuilder::new(buf);
        b.add_w2r(&self.temp_imgs1[0])
            .add_w2r(&self.temp_imgs1[1])
            .add_w2r(&self.temp_imgs1[2])
            .add_r2w_many(&self.temp_imgs2)
            .build();
        self.pipelines[1].bind(buf);
        pass.descriptor_sets[0].bind(buf, &self.pipelines[1]);
        buf.dispatch(threads_x, threads_y, 1)?;

        // third
        let mut b = BarrierBuilder::new(buf);
        b.add_w2r_many(&self.temp_imgs2).add_r2w_many(&self.temp_imgs1).build();
        self.pipelines[2].bind(buf);
        pass.descriptor_sets[1].bind(buf, &self.pipelines[2]);
        buf.dispatch(threads_x, threads_y, 1)?;

        // fourth
        let mut b = BarrierBuilder::new(buf);
        b.add_w2r_many(&self.temp_imgs1).add_r2w_many(&self.temp_imgs2).build();
        self.pipelines[3].bind(buf);
        pass.descriptor_sets[2].bind(buf, &self.pipelines[3]);
        buf.dispatch(threads_x, threads_y, 1)?;

        // fifth
        let mut b = BarrierBuilder::new(buf);
        b.add_w2r_many(&self.temp_imgs2)
            .add_optional_w2r(self.opt_img1.as_ref())
            .add_w2r(&self.in_img2)
            .add_r2w(&self.out_img1)
            .build();
        self.pipelines[4].bind(buf);
        pass.descriptor_sets[3].bind(buf, &self.pipelines[4]);
        buf.dispatch(threads_x, threads_y, 1)?;

        // sixth
        let mut b = BarrierBuilder::new(buf);
        b.add_w2r_many(&self.in_imgs1[fc2])
            .add_w2r_many(&self.in_imgs1[fc0])
            .add_optional_w2r(self.opt_img1.as_ref())
            .add_optional_w2r(self.opt_img2.as_ref())
            .add_r2w(&self.temp_imgs2[0])
            .add_r2w(&self.temp_imgs2[1])
            .build();
        self.pipelines[5].bind(buf);
        pass.sixth_descriptor_sets[fc0].bind(buf, &self.pipelines[5]);
        buf.dispatch(threads_x, threads_y, 1)?;

        // seventh
        let mut b = BarrierBuilder::new(buf);
        b.add_w2r(&self.temp_imgs2[0])
            .add_w2r(&self.temp_imgs2[1])
            .add_r2w(&self.temp_imgs1[0])
            .add_r2w(&self.temp_imgs1[1])
            .build();
        self.pipelines[6].bind(buf);
        pass.descriptor_sets[4].bind(buf, &self.pipelines[6]);
        buf.dispatch(threads_x, threads_y, 1)?;

        // eighth
        let mut b = BarrierBuilder::new(buf);
        b.add_w2r(&self.temp_imgs1[0])
            .add_w2r(&self.temp_imgs1[1])
            .add_r2w(&self.temp_imgs2[0])
            .add_r2w(&self.temp_imgs2[1])
            .build();
        self.pipelines[7].bind(buf);
        pass.descriptor_sets[5].bind(buf, &self.pipelines[7]);
        buf.dispatch(threads_x, threads_y, 1)?;

        // ninth
        let mut b = BarrierBuilder::new(buf);
        b.add_w2r(&self.temp_imgs2[0])
            .add_w2r(&self.temp_imgs2[1])
            .add_r2w(&self.temp_imgs1[0])
            .add_r2w(&self.temp_imgs1[1])
            .build();
        self.pipelines[8].bind(buf);
        pass.descriptor_sets[6].bind(buf, &self.pipelines[8]);
        buf.dispatch(threads_x, threads_y, 1)?;

        // tenth
        let mut b = BarrierBuilder::new(buf);
        b.add_w2r(&self.temp_imgs1[0])
            .add_w2r(&self.temp_imgs1[1])
            .add_optional_w2r(self.opt_img3.as_ref())
            .add_r2w(&self.out_img2)
            .build();
        self.pipelines[9].bind(buf);
        pass.descriptor_sets[7].bind(buf, &self.pipelines[9]);
        buf.dispatch(threads_x, threads_y, 1)?;
        Ok(())
    }

    pub fn get_out_image1(&self) -> &Image {
        &self.out_img1
    }

    pub fn get_out_image2(&self) -> &Image {
        &self.out_img2
    }
}
