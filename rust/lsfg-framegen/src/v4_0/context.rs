//! Global state and context management for the `lsfg_4_0_*` C ABI.
//!
//! The v4.0 signature pipeline manages its own internal image hierarchy and
//! exports two external images (a 2-layer input array and a 1-layer output).
//! On Android the caller owns `AHardwareBuffer`s rather than OPAQUE_FD exports,
//! so each context imports the caller's AHBs as `VkImage`s and bridges them to
//! the pipeline's external input/output images with `vkCmdCopyImage` plus
//! `QUEUE_FAMILY_EXTERNAL` acquire/release barriers.

use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::transmute;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Mutex, OnceLock};

use ash::vk;

use crate::core::{CommandPool, Fence, Image, Instance, Semaphore};
use crate::error::{CoreError, VulkanError};
use crate::vulkan::Vulkan;
use super::pipeline::{
    ColorSpace, TransferFunction, V4Pipeline, V4PipelineConfig, V4PipelineContext,
};
use super::v4_0_pipeline::get_pipeline_signature;

type CmdBarrier2Fn = unsafe extern "system" fn(vk::CommandBuffer, *const c_void);

unsafe fn load_barrier2(instance: &ash::Instance, device: &ash::Device) -> Result<CmdBarrier2Fn, String> {
    for name in [c"vkCmdPipelineBarrier2", c"vkCmdPipelineBarrier2KHR"] {
        let addr = instance.get_device_proc_addr(device.handle(), name.as_ptr());
        if addr.is_some() {
            return Ok(transmute::<vk::PFN_vkVoidFunction, CmdBarrier2Fn>(addr));
        }
    }
    Err("vkCmdPipelineBarrier2 / vkCmdPipelineBarrier2KHR unavailable".into())
}

struct State {
    instance: Option<Instance>,
    vk: Option<Vulkan>,
    contexts: HashMap<i32, Context>,
}

impl State {
    fn new() -> Self {
        Self { instance: None, vk: None, contexts: HashMap::new() }
    }
}

fn state() -> &'static Mutex<State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(State::new()))
}

fn next_context_id() -> i32 {
    static NEXT_ID: AtomicI32 = AtomicI32::new(1);
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

fn not_initialized() -> CoreError {
    VulkanError::new(
        vk::Result::ERROR_INITIALIZATION_FAILED,
        "LSFG 4.0 not initialized",
    )
    .into()
}

fn calculate_max_iters(width: u32, height: u32, flow: f32) -> u32 {
    let scaled_min = (width.min(height) as f32 * flow).max(1.0);
    let n = (scaled_min.log2().ceil() as i32 - 2).clamp(6, 10);
    n as u32
}

fn hbd_from_format(format: vk::Format) -> Result<u8, CoreError> {
    match format {
        vk::Format::R8G8B8A8_UNORM => Ok(0),
        vk::Format::A2B10G10R10_UNORM_PACK32 => Ok(1),
        vk::Format::R16G16B16A16_SFLOAT => Ok(2),
        _ => Err(CoreError::Runtime(format!(
            "Unsupported LSFG 4.0 image format: {format:?}"
        ))),
    }
}

fn add_external_barrier(
    barriers: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
    image: &Image,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
    src_qfi: u32,
    dst_qfi: u32,
) {
    barriers.push(vk::ImageMemoryBarrier2 {
        src_stage_mask: src_stage,
        src_access_mask: src_access,
        dst_stage_mask: dst_stage,
        dst_access_mask: dst_access,
        old_layout: vk::ImageLayout::GENERAL,
        new_layout: vk::ImageLayout::GENERAL,
        src_queue_family_index: src_qfi,
        dst_queue_family_index: dst_qfi,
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

fn emit_barriers(
    cmdbuf: vk::CommandBuffer,
    barriers: &[vk::ImageMemoryBarrier2<'_>],
    cmd_barrier2: CmdBarrier2Fn,
) {
    if barriers.is_empty() {
        return;
    }
    let dep = vk::DependencyInfo {
        image_memory_barrier_count: barriers.len() as u32,
        p_image_memory_barriers: barriers.as_ptr(),
        ..Default::default()
    };
    unsafe { cmd_barrier2(cmdbuf, &dep as *const _ as *const c_void) };
}

fn emit_full_memory_barrier(cmdbuf: vk::CommandBuffer, cmd_barrier2: CmdBarrier2Fn) {
    let mem = vk::MemoryBarrier2 {
        src_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
        src_access_mask: vk::AccessFlags2::MEMORY_WRITE,
        dst_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
        dst_access_mask: vk::AccessFlags2::MEMORY_READ,
        ..Default::default()
    };
    let dep = vk::DependencyInfo {
        memory_barrier_count: 1,
        p_memory_barriers: &mem,
        ..Default::default()
    };
    unsafe { cmd_barrier2(cmdbuf, &dep as *const _ as *const c_void) };
}

fn copy_image_region(
    dev: &ash::Device,
    cmdbuf: vk::CommandBuffer,
    src: vk::Image,
    src_layer: u32,
    dst: vk::Image,
    dst_layer: u32,
    extent: vk::Extent2D,
) {
    let copy = vk::ImageCopy {
        src_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: src_layer,
            layer_count: 1,
        },
        src_offset: vk::Offset3D::default(),
        dst_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: dst_layer,
            layer_count: 1,
        },
        dst_offset: vk::Offset3D::default(),
        extent: vk::Extent3D { width: extent.width, height: extent.height, depth: 1 },
    };
    unsafe {
        dev.cmd_copy_image(
            cmdbuf,
            src,
            vk::ImageLayout::GENERAL,
            dst,
            vk::ImageLayout::GENERAL,
            &[copy],
        );
    }
}

fn begin_reusable(dev: &ash::Device, cmdbuf: vk::CommandBuffer) -> Result<(), CoreError> {
    unsafe {
        dev.begin_command_buffer(
            cmdbuf,
            &vk::CommandBufferBeginInfo {
                flags: vk::CommandBufferUsageFlags::SIMULTANEOUS_USE,
                ..Default::default()
            },
        )
    }
    .map_err(|res| VulkanError::new(res, "Failed to begin v4.0 command buffer"))?;
    Ok(())
}

fn allocate_cmdbufs(dev: &ash::Device, pool: vk::CommandPool, count: u32) -> Result<Vec<vk::CommandBuffer>, CoreError> {
    unsafe {
        dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo {
            command_pool: pool,
            level: vk::CommandBufferLevel::PRIMARY,
            command_buffer_count: count,
            ..Default::default()
        })
    }
    .map_err(|res| VulkanError::new(res, "Failed to allocate v4.0 command buffers").into())
}

fn submit_raw(
    dev: &ash::Device,
    queue: vk::Queue,
    cmdbufs: &[vk::CommandBuffer],
    wait: Option<vk::Semaphore>,
    signal: Option<vk::Semaphore>,
    fence: vk::Fence,
) -> Result<(), CoreError> {
    let mut wait_array = Vec::with_capacity(1);
    let mut signal_array = Vec::with_capacity(1);
    if let Some(s) = wait {
        wait_array.push(s);
    }
    if let Some(s) = signal {
        signal_array.push(s);
    }
    let wait_stages = [vk::PipelineStageFlags::TOP_OF_PIPE];
    let info = vk::SubmitInfo {
        wait_semaphore_count: wait_array.len() as u32,
        p_wait_semaphores: wait_array.as_ptr(),
        p_wait_dst_stage_mask: wait_stages.as_ptr(),
        command_buffer_count: cmdbufs.len() as u32,
        p_command_buffers: cmdbufs.as_ptr(),
        signal_semaphore_count: signal_array.len() as u32,
        p_signal_semaphores: signal_array.as_ptr(),
        ..Default::default()
    };
    unsafe { dev.queue_submit(queue, &[info], fence) }
        .map_err(|res| VulkanError::new(res, "Failed to submit v4.0 command buffer").into())
}

// Several fields are retained purely for RAII lifetime (imported AHB images and
// the command pool that owns the recorded command buffers).
#[allow(dead_code)]
struct Context {
    pipeline: V4Pipeline,
    in_img_0: Image,
    in_img_1: Image,
    out_imgs: Vec<Image>,
    /// Command pool declared last so command buffers are freed before it.
    cmd_pool: CommandPool,
    pre_cmd_normal: vk::CommandBuffer,
    pre_cmd_swap: vk::CommandBuffer,
    post_cmds: Vec<vk::CommandBuffer>,
    barrier_cmd: vk::CommandBuffer,
    /// Alternating binary semaphores chaining submissions, mirroring upstream's
    /// timeline semaphores so image caches are flushed between passes.
    sync_sems: [Semaphore; 2],
    fence: Fence,
    fence_pending: bool,
    /// Imported semaphores kept alive until the submitting fence completes.
    pending_sems: Vec<Semaphore>,
    iteration: u32,
    generation_count: usize,
}

impl Context {
    fn new(
        vk: &Vulkan,
        in_img_0: Image,
        in_img_1: Image,
        out_imgs: Vec<Image>,
        extent: vk::Extent2D,
        format: vk::Format,
    ) -> Result<Self, CoreError> {
        if vk.generation_count == 0 {
            return Err(CoreError::Runtime("LSFG 4.0 generation_count must be > 0".into()));
        }
        let hbd = hbd_from_format(format)?;
        let dev = vk.device.ash_device();
        let cmd_barrier2 = unsafe { load_barrier2(vk.device.ash_instance(), dev) }
            .map_err(CoreError::Runtime)?;

        let pctx = V4PipelineContext {
            instance: vk.device.ash_instance(),
            device: dev,
            physical_device: vk.device.get_physical_device(),
            queue: vk.device.get_compute_queue(),
            queue_family_index: vk.device.get_compute_family_idx(),
            pipeline_cache: vk.device.cache(),
        };
        let config = V4PipelineConfig {
            extent,
            flow: vk.flow_scale,
            perf: false,
            hbd,
            iters: calculate_max_iters(extent.width, extent.height, vk.flow_scale),
            color_space: if vk.is_hdr { ColorSpace::Hdr10 } else { ColorSpace::Srgb },
            transfer_function: if vk.is_hdr {
                TransferFunction::Hdr10Pq
            } else {
                TransferFunction::Srgb
            },
            exportable_external: false,
        };
        let pipeline = V4Pipeline::new(&pctx, &vk.library, get_pipeline_signature(), config)
            .map_err(CoreError::Runtime)?;
        vk.device.persist_pipeline_cache();
        let ext_in = pipeline
            .external_inputs()
            .first()
            .copied()
            .ok_or_else(|| CoreError::Runtime("v4.0 pipeline has no external input".into()))?;
        let ext_out = pipeline
            .external_outputs()
            .first()
            .copied()
            .ok_or_else(|| CoreError::Runtime("v4.0 pipeline has no external output".into()))?;
        if ext_in.extent != extent || ext_out.extent != extent {
            return Err(CoreError::Runtime(format!(
                "v4.0 pipeline external extent mismatch: in={:?} out={:?} expected={:?}",
                ext_in.extent, ext_out.extent, extent
            )));
        }
        if ext_in.format != format || ext_out.format != format {
            return Err(CoreError::Runtime(format!(
                "v4.0 pipeline external format mismatch: in={:?} out={:?} expected={:?}",
                ext_in.format, ext_out.format, format
            )));
        }

        let cmd_pool = CommandPool::new(&vk.device)?;
        let total = 3 + out_imgs.len() as u32;
        let buffers = allocate_cmdbufs(dev, cmd_pool.handle(), total)?;
        let pre_cmd_normal = buffers[0];
        let pre_cmd_swap = buffers[1];
        let barrier_cmd = buffers[2];
        let post_cmds = buffers[3..].to_vec();

        let qfi = vk.device.get_compute_family_idx();
        // Pre-pass: acquire external AHB inputs, copy into the 2-layer pipeline
        // external input image. Shader contract: layer `iteration % 2` is the
        // current frame and layer `(iteration + 1) % 2` is the previous frame.
        // The caller alternates its two AHBs each capture in lockstep with
        // iteration parity, so record both orders and let it select the one
        // matching its slot parity (`swap_inputs`).
        let mut record_pre_cmd = |pre_cmd: vk::CommandBuffer, swap: bool| -> Result<(), CoreError> {
            begin_reusable(dev, pre_cmd)?;
            let mut barriers = Vec::with_capacity(3);
            add_external_barrier(
                &mut barriers, &in_img_0,
                vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ,
                vk::QUEUE_FAMILY_EXTERNAL, qfi,
            );
            add_external_barrier(
                &mut barriers, &in_img_1,
                vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ,
                vk::QUEUE_FAMILY_EXTERNAL, qfi,
            );
            barriers.push(vk::ImageMemoryBarrier2 {
                src_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access_mask: vk::AccessFlags2::SHADER_READ,
                dst_stage_mask: vk::PipelineStageFlags2::TRANSFER,
                dst_access_mask: vk::AccessFlags2::TRANSFER_WRITE,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::GENERAL,
                image: ext_in.image,
                subresource_range: vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    level_count: 1,
                    layer_count: ext_in.layers,
                    ..Default::default()
                },
                ..Default::default()
            });
            emit_barriers(pre_cmd, &barriers, cmd_barrier2);
            let (prev_img, cur_img) = if swap {
                (&in_img_1, &in_img_0)
            } else {
                (&in_img_0, &in_img_1)
            };
            copy_image_region(dev, pre_cmd, prev_img.handle(), 0, ext_in.image, 0, extent);
            copy_image_region(dev, pre_cmd, cur_img.handle(), 0, ext_in.image, 1, extent);
            unsafe { dev.end_command_buffer(pre_cmd) }
                .map_err(|res| VulkanError::new(res, "Failed to end v4.0 pre command buffer"))?;
            Ok(())
        };
        record_pre_cmd(pre_cmd_normal, false)?;
        record_pre_cmd(pre_cmd_swap, true)?;

        // Post-pass for each caller output AHB: acquire, copy from pipeline
        // external output, release back to the external queue family.
        for (post_idx, (&post_cmd, out_img)) in post_cmds.iter().zip(&out_imgs).enumerate() {
            begin_reusable(dev, post_cmd)?;
            let mut barriers = Vec::with_capacity(3);
            barriers.push(vk::ImageMemoryBarrier2 {
                src_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access_mask: vk::AccessFlags2::SHADER_WRITE,
                dst_stage_mask: vk::PipelineStageFlags2::TRANSFER,
                dst_access_mask: vk::AccessFlags2::TRANSFER_READ,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::GENERAL,
                image: ext_out.image,
                subresource_range: vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    level_count: 1,
                    layer_count: ext_out.layers,
                    ..Default::default()
                },
                ..Default::default()
            });
            add_external_barrier(
                &mut barriers, out_img,
                vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE,
                vk::QUEUE_FAMILY_EXTERNAL, qfi,
            );
            emit_barriers(post_cmd, &barriers, cmd_barrier2);
            copy_image_region(dev, post_cmd, ext_out.image, 0, out_img.handle(), 0, extent);
            barriers.clear();
            add_external_barrier(
                &mut barriers, out_img,
                vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE, vk::AccessFlags2::NONE,
                qfi, vk::QUEUE_FAMILY_EXTERNAL,
            );
            if post_idx + 1 == post_cmds.len() {
                add_external_barrier(
                    &mut barriers, &in_img_0,
                    vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE, vk::AccessFlags2::NONE,
                    qfi, vk::QUEUE_FAMILY_EXTERNAL,
                );
                add_external_barrier(
                    &mut barriers, &in_img_1,
                    vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE, vk::AccessFlags2::NONE,
                    qfi, vk::QUEUE_FAMILY_EXTERNAL,
                );
            }
            emit_barriers(post_cmd, &barriers, cmd_barrier2);
            unsafe { dev.end_command_buffer(post_cmd) }
                .map_err(|res| VulkanError::new(res, "Failed to end v4.0 post command buffer"))?;
        }

        begin_reusable(dev, barrier_cmd)?;
        emit_full_memory_barrier(barrier_cmd, cmd_barrier2);
        let image_barriers = pipeline.full_image_barriers();
        emit_barriers(barrier_cmd, &image_barriers, cmd_barrier2);
        unsafe { dev.end_command_buffer(barrier_cmd) }
            .map_err(|res| VulkanError::new(res, "Failed to end v4.0 barrier command buffer"))?;

        Ok(Self {
            pipeline,
            in_img_0,
            in_img_1,
            out_imgs,
            cmd_pool,
            pre_cmd_normal,
            pre_cmd_swap,
            post_cmds,
            barrier_cmd,
            sync_sems: [
                Semaphore::new(&vk.device, None)?,
                Semaphore::new(&vk.device, None)?,
            ],
            fence: Fence::new(&vk.device)?,
            fence_pending: false,
            pending_sems: Vec::new(),
            iteration: 0,
            generation_count: vk.generation_count as usize,
        })
    }

    fn present(&mut self, vk: &Vulkan, in_sem: i32, out_sem: &[i32], swap_inputs: bool) -> Result<(), CoreError> {
        let dev = vk.device.ash_device();
        let queue = vk.device.get_compute_queue();

        if self.fence_pending {
            if !self.fence.wait(u64::MAX)? {
                return Err(VulkanError::new(vk::Result::TIMEOUT, "Fence wait timed out").into());
            }
            self.fence.reset()?;
            self.fence_pending = false;
            self.pending_sems.clear();
        }

        let wait_sem = if in_sem >= 0 {
            let sem = Semaphore::new_with_fd(&vk.device, in_sem)?;
            self.pending_sems.push(sem.clone());
            Some(sem)
        } else {
            None
        };
        let mut signal_sems: Vec<Option<Semaphore>> = Vec::with_capacity(self.out_imgs.len());
        for &fd in out_sem.iter().take(self.out_imgs.len()) {
            if fd >= 0 {
                let sem = Semaphore::new_with_fd(&vk.device, fd)?;
                self.pending_sems.push(sem.clone());
                signal_sems.push(Some(sem));
            } else {
                signal_sems.push(None);
            }
        }
        while signal_sems.len() < self.out_imgs.len() {
            signal_sems.push(None);
        }

        self.pipeline.mapped_buffer_mut().iteration = self.iteration;
        self.iteration = self.iteration.wrapping_add(1);

        let cmdbufs = self.pipeline.cmdbufs();
        if cmdbufs.len() < 2 {
            return Err(CoreError::Runtime("v4.0 pipeline has fewer than 2 command buffers".into()));
        }
        let pre_pass = cmdbufs[0];
        let main_pass = cmdbufs[1];

        let mut submits: Vec<(vk::CommandBuffer, Option<vk::Semaphore>, vk::Fence)> = Vec::new();

        // 1. Copy caller inputs into the pipeline's external input image in
        //    (previous, current) order.
        let pre_cmd = if swap_inputs { self.pre_cmd_swap } else { self.pre_cmd_normal };
        submits.push((pre_cmd, None, vk::Fence::null()));
        submits.push((self.barrier_cmd, None, vk::Fence::null()));
        // 2. Pre-pass (all temporal/mipmap/alpha/beta work).
        submits.push((pre_pass, None, vk::Fence::null()));
        submits.push((self.barrier_cmd, None, vk::Fence::null()));

        // 3. For every generated frame: update the timestamp uniform, run the
        //    main pass, then copy the external output to the caller's AHB.
        for i in 0..self.generation_count {
            let trans = self.pipeline.build_trans_cmdbuf(
                dev,
                self.iteration,
                i as u32,
                self.generation_count as u32,
            )
            .map_err(CoreError::Runtime)?;
            submits.push((trans, None, vk::Fence::null()));
            submits.push((self.barrier_cmd, None, vk::Fence::null()));
            submits.push((main_pass, None, vk::Fence::null()));
            submits.push((self.barrier_cmd, None, vk::Fence::null()));
            let fence = if i + 1 == self.generation_count {
                self.fence.handle()
            } else {
                vk::Fence::null()
            };
            let signal = if i < self.post_cmds.len() {
                signal_sems[i].as_ref().map(Semaphore::handle)
            } else {
                None
            };
            let cmd = if i < self.post_cmds.len() {
                self.post_cmds[i]
            } else {
                self.barrier_cmd
            };
            submits.push((cmd, signal, fence));
        }

        let last = submits.len() - 1;
        let mut wait = wait_sem.as_ref().map(Semaphore::handle);
        for (i, (cmd, signal, fence)) in submits.into_iter().enumerate() {
            let sem = self.sync_sems[i % 2].handle();
            let (wait_now, signal_now) = if i == last {
                (wait, signal)
            } else {
                (wait, Some(sem))
            };
            submit_raw(dev, queue, &[cmd], wait_now, signal_now, fence)?;
            wait = if i == last { None } else { Some(sem) };
        }
        self.fence_pending = true;
        Ok(())
    }

    fn wait_pending(&mut self) -> Result<(), CoreError> {
        if self.fence_pending {
            if !self.fence.wait(u64::MAX)? {
                return Err(VulkanError::new(vk::Result::TIMEOUT, "Fence wait timed out").into());
            }
            self.fence.reset()?;
            self.fence_pending = false;
            self.pending_sems.clear();
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Public API used by c_api.rs
// ---------------------------------------------------------------------------

pub fn initialize(
    device_uuid: u64,
    is_hdr: bool,
    flow_scale: f32,
    generation_count: u64,
    loader: impl Fn(&str) -> Vec<u8> + Send + Sync + 'static,
) -> Result<(), CoreError> {
    let mut guard = state().lock().unwrap();
    let st = &mut *guard;
    if st.instance.is_some() || st.vk.is_some() {
        return Ok(());
    }
    let instance = Instance::new()?;
    let device = crate::core::Device::new(&instance, device_uuid)?;
    let vk = Vulkan::new(device, generation_count, flow_scale, is_hdr, loader)?;
    st.instance = Some(instance);
    st.vk = Some(vk);
    st.contexts.clear();
    Ok(())
}

pub fn create_context(
    in0: i32,
    in1: i32,
    out_n: &[i32],
    extent: vk::Extent2D,
    format: vk::Format,
) -> Result<i32, CoreError> {
    let mut guard = state().lock().unwrap();
    let st = &mut *guard;
    let vk = st.vk.as_ref().ok_or_else(not_initialized)?;
    let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
    let in_img_0 = Image::new_with_fd(&vk.device, extent, format, usage, vk::ImageAspectFlags::COLOR, in0)?;
    let in_img_1 = Image::new_with_fd(&vk.device, extent, format, usage, vk::ImageAspectFlags::COLOR, in1)?;
    let mut out_imgs = Vec::with_capacity(out_n.len());
    for &fd in out_n {
        out_imgs.push(Image::new_with_fd(
            &vk.device,
            extent,
            format,
            usage,
            vk::ImageAspectFlags::COLOR,
            fd,
        )?);
    }
    let ctx = Context::new(vk, in_img_0, in_img_1, out_imgs, extent, format)?;
    let id = next_context_id();
    st.contexts.insert(id, ctx);
    Ok(id)
}

pub fn create_context_from_ahb(
    in0: *mut vk::AHardwareBuffer,
    in1: *mut vk::AHardwareBuffer,
    out_n: &[*mut vk::AHardwareBuffer],
    extent: vk::Extent2D,
    format: vk::Format,
) -> Result<i32, CoreError> {
    let mut guard = state().lock().unwrap();
    let st = &mut *guard;
    let vk = st.vk.as_ref().ok_or_else(not_initialized)?;
    let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
    let in_img_0 = Image::new_with_ahb(
        &vk.device, extent, format, usage, vk::ImageAspectFlags::COLOR, in0,
    )?;
    let in_img_1 = Image::new_with_ahb(
        &vk.device, extent, format, usage, vk::ImageAspectFlags::COLOR, in1,
    )?;
    let mut out_imgs = Vec::with_capacity(out_n.len());
    for &ahb in out_n {
        out_imgs.push(Image::new_with_ahb(
            &vk.device, extent, format, usage, vk::ImageAspectFlags::COLOR, ahb,
        )?);
    }
    let ctx = Context::new(vk, in_img_0, in_img_1, out_imgs, extent, format)?;
    let id = next_context_id();
    st.contexts.insert(id, ctx);
    Ok(id)
}

pub fn present_context(id: i32, in_sem: i32, out_sem: &[i32], swap_inputs: bool) -> Result<(), CoreError> {
    let mut guard = state().lock().unwrap();
    let st = &mut *guard;
    let vk = st.vk.as_ref().ok_or_else(not_initialized)?;
    let ctx = st.contexts.get_mut(&id).ok_or_else(|| {
        CoreError::Vulkan(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Context not found"))
    })?;
    ctx.present(vk, in_sem, out_sem, swap_inputs)
}

pub fn delete_context(id: i32) -> Result<(), CoreError> {
    let mut guard = state().lock().unwrap();
    let st = &mut *guard;
    let vk = st.vk.as_ref().ok_or_else(not_initialized)?;
    if !st.contexts.contains_key(&id) {
        return Err(VulkanError::new(vk::Result::ERROR_DEVICE_LOST, "No such context").into());
    }
    if let Some(ctx) = st.contexts.get_mut(&id) {
        let _ = ctx.wait_pending();
    }
    unsafe { vk.device.ash_device().device_wait_idle() }
        .map_err(|res| VulkanError::new(res, "Failed to wait for device idle"))?;
    st.contexts.remove(&id);
    Ok(())
}

pub fn finalize() {
    let mut guard = state().lock().unwrap();
    let st = &mut *guard;
    if st.instance.is_none() && st.vk.is_none() {
        return;
    }
    if let Some(vk) = st.vk.as_ref() {
        let _ = unsafe { vk.device.ash_device().device_wait_idle() };
    }
    st.contexts.clear();
    st.vk = None;
    st.instance = None;
}

pub fn wait_idle() {
    let guard = state().lock().unwrap();
    if let Some(vk) = guard.vk.as_ref() {
        let _ = unsafe { vk.device.ash_device().device_wait_idle() };
    }
}
