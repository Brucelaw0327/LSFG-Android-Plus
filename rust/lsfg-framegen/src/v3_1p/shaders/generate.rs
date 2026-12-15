use ash::vk;

use crate::common::BarrierBuilder;
use crate::core::{Buffer, CommandBuffer, DescriptorSet, Image, Pipeline, Sampler, ShaderModule};
use crate::error::CoreError;
use crate::vulkan::Vulkan;

struct GeneratePass {
    buffer: Buffer,
    descriptor_sets: [DescriptorSet; 2],
}

pub struct Generate {
    shader_module: ShaderModule,
    pipeline: Pipeline,
    samplers: [Sampler; 2],
    passes: Vec<GeneratePass>,
    in_img1: Image,
    in_img2: Image,
    in_img3: Image,
    in_img4: Image,
    in_img5: Image,
    out_imgs: Vec<Image>,
}

impl Generate {
    fn build(
        vk: &Vulkan,
        in_img1: Image,
        in_img2: Image,
        in_img3: Image,
        in_img4: Image,
        in_img5: Image,
        out_imgs: Vec<Image>,
    ) -> Result<Self, CoreError> {
        let shader_module = vk.shaders.get_shader(
            &vk.device,
            "p_generate",
            &[
                (1, vk::DescriptorType::UNIFORM_BUFFER),
                (2, vk::DescriptorType::SAMPLER),
                (5, vk::DescriptorType::SAMPLED_IMAGE),
                (1, vk::DescriptorType::STORAGE_IMAGE),
            ],
        )?;
        let pipeline = vk.shaders.get_pipeline(&vk.device, "p_generate")?;
        let samplers = [
            vk.resources.get_sampler(
                &vk.device,
                vk::SamplerAddressMode::CLAMP_TO_BORDER,
                vk::CompareOp::NEVER,
                false,
            )?,
            vk.resources.get_sampler(
                &vk.device,
                vk::SamplerAddressMode::CLAMP_TO_EDGE,
                vk::CompareOp::ALWAYS,
                false,
            )?,
        ];

        let mut passes = Vec::with_capacity(vk.generation_count as usize);
        for i in 0..vk.generation_count {
            let buffer = vk.resources.get_buffer(
                &vk.device,
                (i + 1) as f32 / (vk.generation_count + 1) as f32,
                false,
                false,
            )?;
            let mut sets = Vec::with_capacity(2);
            for j in 0..2 {
                let set = DescriptorSet::new(&vk.device, &vk.descriptor_pool, &shader_module)?;
                let (first, second) = if j == 0 {
                    (&in_img2, &in_img1)
                } else {
                    (&in_img1, &in_img2)
                };
                set.update(&vk.device)
                    .add_buffer(vk::DescriptorType::UNIFORM_BUFFER, &buffer)
                    .add_samplers(vk::DescriptorType::SAMPLER, &samplers)
                    .add_image(vk::DescriptorType::SAMPLED_IMAGE, first)
                    .add_image(vk::DescriptorType::SAMPLED_IMAGE, second)
                    .add_image(vk::DescriptorType::SAMPLED_IMAGE, &in_img3)
                    .add_image(vk::DescriptorType::SAMPLED_IMAGE, &in_img4)
                    .add_image(vk::DescriptorType::SAMPLED_IMAGE, &in_img5)
                    .add_image(vk::DescriptorType::STORAGE_IMAGE, &out_imgs[i as usize])
                    .build();
                sets.push(set);
            }
            let sets: [DescriptorSet; 2] = [sets[0].clone(), sets[1].clone()];
            passes.push(GeneratePass {
                buffer,
                descriptor_sets: sets,
            });
        }

        Ok(Self {
            shader_module,
            pipeline,
            samplers,
            passes,
            in_img1,
            in_img2,
            in_img3,
            in_img4,
            in_img5,
            out_imgs,
        })
    }

    pub fn new(
        vk: &Vulkan,
        in_img1: Image,
        in_img2: Image,
        in_img3: Image,
        in_img4: Image,
        in_img5: Image,
        fds: &[i32],
        format: vk::Format,
    ) -> Result<Self, CoreError> {
        let extent = in_img1.get_extent();
        let mut out_imgs = Vec::with_capacity(vk.generation_count as usize);
        for i in 0..vk.generation_count as usize {
            let fd = if fds.is_empty() {
                -1
            } else {
                *fds.get(i).expect("output fd missing")
            };
            out_imgs.push(Image::new_with_fd(
                &vk.device,
                extent,
                format,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::COLOR,
                fd,
            )?);
        }
        Self::build(vk, in_img1, in_img2, in_img3, in_img4, in_img5, out_imgs)
    }

    pub fn new_with_output_images(
        vk: &Vulkan,
        in_img1: Image,
        in_img2: Image,
        in_img3: Image,
        in_img4: Image,
        in_img5: Image,
        out_imgs: Vec<Image>,
    ) -> Result<Self, CoreError> {
        Self::build(vk, in_img1, in_img2, in_img3, in_img4, in_img5, out_imgs)
    }

    pub fn dispatch(&self, buf: &CommandBuffer, frame_count: u64, pass_idx: u64) -> Result<(), CoreError> {
        let pass = &self.passes[pass_idx as usize];
        let extent = self.in_img1.get_extent();
        let threads_x = (extent.width + 15) >> 4;
        let threads_y = (extent.height + 15) >> 4;

        let mut b = BarrierBuilder::new(buf);
        b.add_w2r(&self.in_img1)
            .add_w2r(&self.in_img2)
            .add_w2r(&self.in_img3)
            .add_w2r(&self.in_img4)
            .add_w2r(&self.in_img5)
            .add_r2w(&self.out_imgs[pass_idx as usize])
            .build();

        self.pipeline.bind(buf);
        pass.descriptor_sets[(frame_count % 2) as usize].bind(buf, &self.pipeline);
        buf.dispatch(threads_x, threads_y, 1)
    }

    pub fn get_out_images(&self) -> &Vec<Image> {
        &self.out_imgs
    }
}