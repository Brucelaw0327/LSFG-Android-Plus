use ash::vk;

#[cfg(target_os = "android")]
use crate::common::cmd_pipeline_barrier2;
use crate::core::{CommandBuffer, Fence, Image, Semaphore};
use crate::error::{CoreError, VulkanError};
use crate::vulkan::Vulkan;
use super::shaders::{Alpha, Beta, Delta, Gamma, Generate, Mipmaps};

#[derive(Default)]
struct RenderData {
    in_semaphore: Option<Semaphore>,
    internal_semaphores: Vec<Semaphore>,
    out_semaphores: Vec<Option<Semaphore>>,
    completion_fences: Vec<Fence>,
    cmd_buffer1: Option<CommandBuffer>,
    cmd_buffers2: Vec<CommandBuffer>,
    should_wait: bool,
}

pub struct Context {
    in_img_0: Image,
    in_img_1: Image,
    frame_idx: u64,
    data: Vec<RenderData>,
    mipmaps: Mipmaps,
    alpha: Vec<Alpha>,
    beta: Beta,
    gamma: Vec<Gamma>,
    delta: Vec<Delta>,
    generate: Generate,
}

fn build_shader_chain(
    vk: &Vulkan,
    in_img_0: Image,
    in_img_1: Image,
    build_generate: impl FnOnce(&Vulkan, Image, Image, Image, Image, Image) -> Result<Generate, CoreError>,
) -> Result<(Mipmaps, Vec<Alpha>, Beta, Vec<Gamma>, Vec<Delta>, Generate), CoreError> {
    let mipmaps = Mipmaps::new(vk, in_img_0.clone(), in_img_1.clone())?;
    let mut alpha = Vec::with_capacity(7);
    for i in 0..7 {
        alpha.push(Alpha::new(vk, mipmaps.get_out_images()[i].clone())?);
    }
    let beta = Beta::new(vk, alpha[0].get_out_images().clone())?;
    let mut gamma: Vec<Gamma> = Vec::with_capacity(7);
    let mut delta: Vec<Delta> = Vec::with_capacity(3);
    for i in 0..7usize {
        let opt_img = if i == 0 {
            None
        } else {
            Some(gamma[i - 1].get_out_image().clone())
        };
        let beta_idx = std::cmp::min(6 - i, 5);
        gamma.push(Gamma::new(
            vk,
            alpha[6 - i].get_out_images().clone(),
            beta.get_out_images()[beta_idx].clone(),
            opt_img,
        )?);
        if i < 4 {
            continue;
        }
        let opt1 = if i == 4 {
            None
        } else {
            Some(gamma[i - 1].get_out_image().clone())
        };
        let opt2 = if i == 4 {
            None
        } else {
            Some(delta[i - 5].get_out_image1().clone())
        };
        let opt3 = if i == 4 {
            None
        } else {
            Some(delta[i - 5].get_out_image2().clone())
        };
        delta.push(Delta::new(
            vk,
            alpha[6 - i].get_out_images().clone(),
            beta.get_out_images()[6 - i].clone(),
            opt1,
            opt2,
            opt3,
        )?);
    }
    let generate = build_generate(
        vk,
        in_img_0,
        in_img_1,
        gamma[6].get_out_image().clone(),
        delta[2].get_out_image1().clone(),
        delta[2].get_out_image2().clone(),
    )?;
    Ok((mipmaps, alpha, beta, gamma, delta, generate))
}

#[cfg(target_os = "android")]
fn add_external_acquire(
    barriers: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
    vk: &Vulkan,
    image: &Image,
    access_mask: vk::AccessFlags2,
) {
    if !image.is_external_shared() {
        return;
    }
    barriers.push(vk::ImageMemoryBarrier2 {
        src_stage_mask: vk::PipelineStageFlags2::TOP_OF_PIPE,
        src_access_mask: vk::AccessFlags2::NONE,
        dst_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
        dst_access_mask: access_mask,
        old_layout: image.get_layout(),
        new_layout: vk::ImageLayout::GENERAL,
        src_queue_family_index: vk::QUEUE_FAMILY_EXTERNAL,
        dst_queue_family_index: vk.device.get_compute_family_idx(),
        image: image.handle(),
        subresource_range: vk::ImageSubresourceRange {
            aspect_mask: image.get_aspect_flags(),
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        },
        ..Default::default()
    });
}

#[cfg(target_os = "android")]
fn add_external_release(
    barriers: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
    vk: &Vulkan,
    image: &Image,
    access_mask: vk::AccessFlags2,
) {
    if !image.is_external_shared() {
        return;
    }
    barriers.push(vk::ImageMemoryBarrier2 {
        src_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
        src_access_mask: access_mask,
        dst_stage_mask: vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
        dst_access_mask: vk::AccessFlags2::NONE,
        old_layout: image.get_layout(),
        new_layout: vk::ImageLayout::GENERAL,
        src_queue_family_index: vk.device.get_compute_family_idx(),
        dst_queue_family_index: vk::QUEUE_FAMILY_EXTERNAL,
        image: image.handle(),
        subresource_range: vk::ImageSubresourceRange {
            aspect_mask: image.get_aspect_flags(),
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        },
        ..Default::default()
    });
}

#[cfg(target_os = "android")]
fn emit_external_barriers(buf: &CommandBuffer, barriers: &[vk::ImageMemoryBarrier2<'static>]) {
    if barriers.is_empty() {
        return;
    }
    let dep = vk::DependencyInfo {
        image_memory_barrier_count: barriers.len() as u32,
        p_image_memory_barriers: barriers.as_ptr(),
        ..Default::default()
    };
    cmd_pipeline_barrier2(buf, &dep);
}

impl Context {
    pub fn new(
        vk: &Vulkan,
        in0: i32,
        in1: i32,
        out_n: &[i32],
        extent: vk::Extent2D,
        format: vk::Format,
    ) -> Result<Self, CoreError> {
        let in_img_0 = Image::new_with_fd(
            &vk.device,
            extent,
            format,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
            in0,
        )?;
        let in_img_1 = Image::new_with_fd(
            &vk.device,
            extent,
            format,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
            in1,
        )?;
        let (mipmaps, alpha, beta, gamma, delta, generate) = build_shader_chain(
            vk,
            in_img_0.clone(),
            in_img_1.clone(),
            |vk, i0, i1, g, d1, d2| Generate::new(vk, i0, i1, g, d1, d2, out_n, format),
        )?;
        let data = (0..8).map(|_| RenderData::default()).collect();
        Ok(Self {
            in_img_0,
            in_img_1,
            frame_idx: 0,
            data,
            mipmaps,
            alpha,
            beta,
            gamma,
            delta,
            generate,
        })
    }

    #[cfg(target_os = "android")]
    pub fn new_with_ahb(
        vk: &Vulkan,
        in0: *mut vk::AHardwareBuffer,
        in1: *mut vk::AHardwareBuffer,
        out_n: &[*mut vk::AHardwareBuffer],
        extent: vk::Extent2D,
        format: vk::Format,
    ) -> Result<Self, CoreError> {
        let in_img_0 = Image::new_with_ahb(
            &vk.device,
            extent,
            format,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
            in0,
        )?;
        let in_img_1 = Image::new_with_ahb(
            &vk.device,
            extent,
            format,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
            in1,
        )?;
        let mut out_imgs = Vec::with_capacity(out_n.len());
        for &ahb in out_n {
            out_imgs.push(Image::new_with_ahb(
                &vk.device,
                extent,
                format,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::COLOR,
                ahb,
            )?);
        }
        let (mipmaps, alpha, beta, gamma, delta, generate) = build_shader_chain(
            vk,
            in_img_0.clone(),
            in_img_1.clone(),
            move |vk, i0, i1, g, d1, d2| {
                Generate::new_with_output_images(vk, i0, i1, g, d1, d2, out_imgs)
            },
        )?;
        let data = (0..8).map(|_| RenderData::default()).collect();
        Ok(Self {
            in_img_0,
            in_img_1,
            frame_idx: 0,
            data,
            mipmaps,
            alpha,
            beta,
            gamma,
            delta,
            generate,
        })
    }

    #[allow(unused_variables)]
    pub fn present(&mut self, vk: &Vulkan, in_sem: i32, out_sem: &[i32]) -> Result<(), CoreError> {
        let Context {
            in_img_0,
            in_img_1,
            frame_idx,
            data,
            mipmaps,
            alpha,
            beta,
            gamma,
            delta,
            generate,
        } = self;
        let frame = *frame_idx;
        let gen = vk.generation_count as usize;
        let d = &mut data[(frame % 8) as usize];

        if d.should_wait {
            for fence in &d.completion_fences {
                if !fence.wait(u64::MAX)? {
                    return Err(VulkanError::new(vk::Result::TIMEOUT, "Fence wait timed out").into());
                }
            }
        }
        d.should_wait = true;

        if in_sem >= 0 {
            d.in_semaphore = Some(Semaphore::new_with_fd(&vk.device, in_sem)?);
        }
        let mut internal_semaphores = Vec::with_capacity(gen);
        for _ in 0..gen {
            internal_semaphores.push(Semaphore::new(&vk.device, None)?);
        }

        let waits: Vec<Semaphore> = if in_sem >= 0 {
            vec![d.in_semaphore.as_ref().unwrap().clone()]
        } else {
            Vec::new()
        };

        let cmd1 = CommandBuffer::new(&vk.device, &vk.command_pool)?;
        cmd1.begin()?;
        #[cfg(target_os = "android")]
        {
            let mut barriers = Vec::with_capacity(2);
            add_external_acquire(
                &mut barriers,
                vk,
                in_img_0,
                vk::AccessFlags2::SHADER_READ,
            );
            add_external_acquire(
                &mut barriers,
                vk,
                in_img_1,
                vk::AccessFlags2::SHADER_READ,
            );
            emit_external_barriers(&cmd1, &barriers);
        }
        mipmaps.dispatch(&cmd1, frame)?;
        for i in 0..7 {
            alpha[6 - i].dispatch(&cmd1, frame)?;
        }
        beta.dispatch(&cmd1, frame)?;
        cmd1.end()?;
        cmd1.submit(
            vk.device.get_compute_queue(),
            None,
            &waits,
            None,
            &internal_semaphores,
            None,
        )?;

        let mut out_semaphores = Vec::with_capacity(gen);
        let mut completion_fences = Vec::with_capacity(gen);
        let mut cmd_buffers2 = Vec::with_capacity(gen);
        for pass in 0..gen {
            let internal_semaphore = internal_semaphores[pass].clone();
            let out_semaphore = if in_sem >= 0 {
                let fd = if out_sem.is_empty() { -1 } else { out_sem[pass] };
                Some(Semaphore::new_with_fd(&vk.device, fd)?)
            } else {
                None
            };
            let completion_fence = Fence::new(&vk.device)?;
            let buf2 = CommandBuffer::new(&vk.device, &vk.command_pool)?;
            buf2.begin()?;
            #[cfg(target_os = "android")]
            {
                let mut barriers = Vec::with_capacity(1);
                add_external_acquire(
                    &mut barriers,
                    vk,
                    &generate.get_out_images()[pass],
                    vk::AccessFlags2::SHADER_WRITE,
                );
                emit_external_barriers(&buf2, &barriers);
            }
            for i in 0..7 {
                gamma[i].dispatch(&buf2, frame, pass as u64)?;
                if i >= 4 {
                    delta[i - 4].dispatch(&buf2, frame, pass as u64)?;
                }
            }
            generate.dispatch(&buf2, frame, pass as u64)?;
            #[cfg(target_os = "android")]
            {
                let mut barriers =
                    Vec::with_capacity(if pass + 1 == gen { 3 } else { 1 });
                add_external_release(
                    &mut barriers,
                    vk,
                    &generate.get_out_images()[pass],
                    vk::AccessFlags2::SHADER_WRITE,
                );
                if pass + 1 == gen {
                    add_external_release(
                        &mut barriers,
                        vk,
                        in_img_0,
                        vk::AccessFlags2::SHADER_READ,
                    );
                    add_external_release(
                        &mut barriers,
                        vk,
                        in_img_1,
                        vk::AccessFlags2::SHADER_READ,
                    );
                }
                emit_external_barriers(&buf2, &barriers);
            }
            buf2.end()?;
            let signals: Vec<Semaphore> = if in_sem >= 0 {
                out_semaphore.iter().cloned().collect()
            } else {
                Vec::new()
            };
            buf2.submit(
                vk.device.get_compute_queue(),
                Some(&completion_fence),
                &[internal_semaphore],
                None,
                &signals,
                None,
            )?;
            out_semaphores.push(out_semaphore);
            completion_fences.push(completion_fence);
            cmd_buffers2.push(buf2);
        }

        d.cmd_buffer1 = Some(cmd1);
        d.internal_semaphores = internal_semaphores;
        d.out_semaphores = out_semaphores;
        d.completion_fences = completion_fences;
        d.cmd_buffers2 = cmd_buffers2;
        *frame_idx += 1;
        Ok(())
    }
}