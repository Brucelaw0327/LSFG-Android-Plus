//! Rust port of LSFG-Android-Application/app/src/main/cpp/gpu_postprocess.cpp.
//!
//! Vulkan compute GPU post-processing pipeline built on ash against the
//! C++-created VulkanSession raw handles. Embedded SPIR-V is read from the
//! repository's gpu_postprocess.spv (verified equal to gpu_postprocess_spv.hpp).


use ash::vk;
use ash::vk::Handle;

const SHADER_SPV: &[u8] = include_bytes!(
    "../../../LSFG-Android-Application/app/src/main/cpp/gpu_postprocess.spv"
);

#[repr(C)]
#[derive(Clone, Copy)]
struct PushConstants {
    src_w: i32,
    src_h: i32,
    dst_w: i32,
    dst_h: i32,
    method: i32,
    sharpness: f32,
    strength: f32,
    pad0: f32,
}

struct RawVk {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
}

fn load_raw(instance_raw: u64, device_raw: u64) -> Option<RawVk> {
    if instance_raw == 0 || device_raw == 0 {
        return None;
    }
    let entry = unsafe { ash::Entry::load() }.ok()?;
    let instance = unsafe {
        ash::Instance::load(entry.static_fn(), vk::Instance::from_raw(instance_raw))
    };
    let device = unsafe {
        ash::Device::load(instance.fp_v1_0(), vk::Device::from_raw(device_raw))
    };
    Some(RawVk {
        _entry: entry,
        instance,
        device,
    })
}

pub struct GpuPostProcessor {
    raw_instance: u64,
    raw_device: u64,
    vk: Option<RawVk>,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
}

impl Default for GpuPostProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuPostProcessor {
    pub fn new() -> Self {
        Self {
            raw_instance: 0,
            raw_device: 0,
            vk: None,
            descriptor_set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            descriptor_set: vk::DescriptorSet::null(),
        }
    }

    fn ensure_raw(&mut self, instance_raw: u64, device_raw: u64) -> bool {
        if self.vk.is_some()
            && self.raw_instance == instance_raw
            && self.raw_device == device_raw
        {
            return true;
        }
        if self.vk.is_some() {
            // Device changed without explicit reset: drop old handles without
            // touching the (likely destroyed) old device.
            self.descriptor_set_layout = vk::DescriptorSetLayout::null();
            self.pipeline_layout = vk::PipelineLayout::null();
            self.pipeline = vk::Pipeline::null();
            self.descriptor_pool = vk::DescriptorPool::null();
            self.descriptor_set = vk::DescriptorSet::null();
            self.vk = None;
        }
        let Some(ctx) = load_raw(instance_raw, device_raw) else {
            return false;
        };
        self.raw_instance = instance_raw;
        self.raw_device = device_raw;
        self.vk = Some(ctx);
        true
    }

    fn destroy_resources_with_device(&mut self, device: &ash::Device) {
        if self.descriptor_pool != vk::DescriptorPool::null() {
            unsafe { device.destroy_descriptor_pool(self.descriptor_pool, None) };
        }
        self.descriptor_pool = vk::DescriptorPool::null();
        self.descriptor_set = vk::DescriptorSet::null();
        if self.pipeline != vk::Pipeline::null() {
            unsafe { device.destroy_pipeline(self.pipeline, None) };
        }
        self.pipeline = vk::Pipeline::null();
        if self.pipeline_layout != vk::PipelineLayout::null() {
            unsafe { device.destroy_pipeline_layout(self.pipeline_layout, None) };
        }
        self.pipeline_layout = vk::PipelineLayout::null();
        if self.descriptor_set_layout != vk::DescriptorSetLayout::null() {
            unsafe { device.destroy_descriptor_set_layout(self.descriptor_set_layout, None) };
        }
        self.descriptor_set_layout = vk::DescriptorSetLayout::null();
    }

    pub fn reset(&mut self, instance_raw: u64, device_raw: u64) {
        if instance_raw == 0 || device_raw == 0 {
            self.descriptor_set_layout = vk::DescriptorSetLayout::null();
            self.pipeline_layout = vk::PipelineLayout::null();
            self.pipeline = vk::Pipeline::null();
            self.descriptor_pool = vk::DescriptorPool::null();
            self.descriptor_set = vk::DescriptorSet::null();
            self.vk = None;
            self.raw_instance = 0;
            self.raw_device = 0;
            return;
        }
        if self.vk.is_none()
            || self.raw_instance != instance_raw
            || self.raw_device != device_raw
        {
            // Try loading the given device to destroy resources that belong to it.
            if self.vk.is_some() {
                // Old resources belong to a different device; cannot safely destroy them.
                self.descriptor_set_layout = vk::DescriptorSetLayout::null();
                self.pipeline_layout = vk::PipelineLayout::null();
                self.pipeline = vk::Pipeline::null();
                self.descriptor_pool = vk::DescriptorPool::null();
                self.descriptor_set = vk::DescriptorSet::null();
                self.vk = None;
            }
            if let Some(ctx) = load_raw(instance_raw, device_raw) {
                self.raw_instance = instance_raw;
                self.raw_device = device_raw;
                self.vk = Some(ctx);
            } else {
                return;
            }
        }
        if let Some(ctx) = self.vk.take() {
            self.destroy_resources_with_device(&ctx.device);
        }
        self.vk = None;
        self.raw_instance = 0;
        self.raw_device = 0;
    }

    fn ensure_pipeline(&mut self) -> bool {
        if self.pipeline != vk::Pipeline::null() {
            return true;
        }
        let Some(ctx) = self.vk.take() else {
            return false;
        };
        let ok = self.ensure_pipeline_inner(&ctx.device);
        self.vk = Some(ctx);
        ok
    }

    fn ensure_pipeline_inner(&mut self, device: &ash::Device) -> bool {

        let bindings = [
            vk::DescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                ..Default::default()
            },
            vk::DescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                ..Default::default()
            },
        ];
        let dsl_info = vk::DescriptorSetLayoutCreateInfo {
            binding_count: bindings.len() as u32,
            p_bindings: bindings.as_ptr(),
            ..Default::default()
        };
        self.descriptor_set_layout = match unsafe { device.create_descriptor_set_layout(&dsl_info, None) } {
            Ok(l) if l != vk::DescriptorSetLayout::null() => l,
            _ => {
                self.destroy_resources_with_device(device);
                return false;
            }
        };

        let push_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: std::mem::size_of::<PushConstants>() as u32,
        };
        let layout = self.descriptor_set_layout;
        let pl_info = vk::PipelineLayoutCreateInfo {
            set_layout_count: 1,
            p_set_layouts: &layout,
            push_constant_range_count: 1,
            p_push_constant_ranges: &push_range,
            ..Default::default()
        };
        self.pipeline_layout = match unsafe { device.create_pipeline_layout(&pl_info, None) } {
            Ok(l) if l != vk::PipelineLayout::null() => l,
            _ => {
                self.destroy_resources_with_device(device);
                return false;
            }
        };

        let sm_info = vk::ShaderModuleCreateInfo {
            code_size: SHADER_SPV.len(),
            p_code: SHADER_SPV.as_ptr() as *const u32,
            ..Default::default()
        };
        let shader = match unsafe { device.create_shader_module(&sm_info, None) } {
            Ok(s) => s,
            Err(_) => {
                self.destroy_resources_with_device(device);
                return false;
            }
        };
        let stage = vk::PipelineShaderStageCreateInfo {
            stage: vk::ShaderStageFlags::COMPUTE,
            module: shader,
            p_name: c"main".as_ptr(),
            ..Default::default()
        };
        let pipe_info = vk::ComputePipelineCreateInfo {
            stage,
            layout: self.pipeline_layout,
            ..Default::default()
        };
        let pipe_ok = match unsafe {
            device.create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
        } {
            Ok(v) if !v.is_empty() && v[0] != vk::Pipeline::null() => {
                self.pipeline = v[0];
                true
            }
            _ => false,
        };
        unsafe { device.destroy_shader_module(shader, None) };
        if !pipe_ok {
            self.destroy_resources_with_device(device);
            return false;
        }

        let pool_size = vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_IMAGE,
            descriptor_count: 2,
        };
        let pool_info = vk::DescriptorPoolCreateInfo {
            max_sets: 1,
            pool_size_count: 1,
            p_pool_sizes: &pool_size,
            ..Default::default()
        };
        self.descriptor_pool = match unsafe { device.create_descriptor_pool(&pool_info, None) } {
            Ok(p) if p != vk::DescriptorPool::null() => p,
            _ => {
                self.destroy_resources_with_device(device);
                return false;
            }
        };
        let dsl = self.descriptor_set_layout;
        let alloc_info = vk::DescriptorSetAllocateInfo {
            descriptor_pool: self.descriptor_pool,
            descriptor_set_count: 1,
            p_set_layouts: &dsl,
            ..Default::default()
        };
        let sets = unsafe { device.allocate_descriptor_sets(&alloc_info) };
        match sets {
            Ok(v) if !v.is_empty() && v[0] != vk::DescriptorSet::null() => {
                self.descriptor_set = v[0];
                true
            }
            _ => {
                self.destroy_resources_with_device(device);
                false
            }
        }
    }

    fn make_image_view(&self, image_raw: u64, format_raw: i32) -> vk::ImageView {
        let Some(ctx) = self.vk.as_ref() else {
            return vk::ImageView::null();
        };
        if image_raw == 0 {
            return vk::ImageView::null();
        }
        let info = vk::ImageViewCreateInfo {
            image: vk::Image::from_raw(image_raw),
            view_type: vk::ImageViewType::TYPE_2D,
            format: vk::Format::from_raw(format_raw),
            components: vk::ComponentMapping {
                r: vk::ComponentSwizzle::IDENTITY,
                g: vk::ComponentSwizzle::IDENTITY,
                b: vk::ComponentSwizzle::IDENTITY,
                a: vk::ComponentSwizzle::IDENTITY,
            },
            subresource_range: vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            },
            ..Default::default()
        };
        unsafe { ctx.device.create_image_view(&info, None) }
            .unwrap_or(vk::ImageView::null())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn process(
        &mut self,
        instance_raw: u64,
        device_raw: u64,
        compute_queue_raw: u64,
        compute_family_idx: u32,
        command_pool_raw: u64,
        src_image: u64,
        src_w: u32,
        src_h: u32,
        src_format: i32,
        dst_image: u64,
        dst_w: u32,
        dst_h: u32,
        dst_format: i32,
        method: i32,
        sharpness: f32,
        strength: f32,
    ) -> bool {
        if src_image == 0 || dst_image == 0 {
            return false;
        }
        if !self.ensure_raw(instance_raw, device_raw) {
            return false;
        }
        if !self.ensure_pipeline() {
            return false;
        }
        let Some(ctx) = self.vk.as_ref() else {
            return false;
        };
        let device = &ctx.device;
        let compute_queue = vk::Queue::from_raw(compute_queue_raw);
        let command_pool = vk::CommandPool::from_raw(command_pool_raw);

        let src_view = self.make_image_view(src_image, src_format);
        let dst_view = self.make_image_view(dst_image, dst_format);
        if src_view == vk::ImageView::null() || dst_view == vk::ImageView::null() {
            unsafe {
                if src_view != vk::ImageView::null() {
                    device.destroy_image_view(src_view, None);
                }
                if dst_view != vk::ImageView::null() {
                    device.destroy_image_view(dst_view, None);
                }
            }
            return false;
        }

        let src_info = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: src_view,
            image_layout: vk::ImageLayout::GENERAL,
        };
        let dst_info = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: dst_view,
            image_layout: vk::ImageLayout::GENERAL,
        };
        let writes = [
            vk::WriteDescriptorSet {
                dst_set: self.descriptor_set,
                dst_binding: 0,
                descriptor_count: 1,
                descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
                p_image_info: &src_info,
                ..Default::default()
            },
            vk::WriteDescriptorSet {
                dst_set: self.descriptor_set,
                dst_binding: 1,
                descriptor_count: 1,
                descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
                p_image_info: &dst_info,
                ..Default::default()
            },
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };

        let cbai = vk::CommandBufferAllocateInfo {
            command_pool,
            level: vk::CommandBufferLevel::PRIMARY,
            command_buffer_count: 1,
            ..Default::default()
        };
        let buffers = unsafe { device.allocate_command_buffers(&cbai) };
        let Ok(buffers) = buffers else {
            unsafe {
                device.destroy_image_view(src_view, None);
                device.destroy_image_view(dst_view, None);
            }
            return false;
        };
        let Some(cb) = buffers.first().copied() else {
            unsafe {
                device.destroy_image_view(src_view, None);
                device.destroy_image_view(dst_view, None);
            }
            return false;
        };

        let bi = vk::CommandBufferBeginInfo {
            flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
            ..Default::default()
        };
        if unsafe { device.begin_command_buffer(cb, &bi) }.is_err() {
            unsafe {
                device.free_command_buffers(command_pool, &[cb]);
                device.destroy_image_view(src_view, None);
                device.destroy_image_view(dst_view, None);
            }
            return false;
        }

        let foreign = vk::QUEUE_FAMILY_EXTERNAL;
        let to_src = vk::ImageMemoryBarrier {
            src_access_mask: vk::AccessFlags::empty(),
            dst_access_mask: vk::AccessFlags::SHADER_READ,
            old_layout: vk::ImageLayout::UNDEFINED,
            new_layout: vk::ImageLayout::GENERAL,
            src_queue_family_index: foreign,
            dst_queue_family_index: compute_family_idx,
            image: vk::Image::from_raw(src_image),
            subresource_range: vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            },
            ..Default::default()
        };
        let to_dst = vk::ImageMemoryBarrier {
            src_access_mask: vk::AccessFlags::empty(),
            dst_access_mask: vk::AccessFlags::SHADER_WRITE,
            old_layout: vk::ImageLayout::UNDEFINED,
            new_layout: vk::ImageLayout::GENERAL,
            src_queue_family_index: foreign,
            dst_queue_family_index: compute_family_idx,
            image: vk::Image::from_raw(dst_image),
            subresource_range: vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            },
            ..Default::default()
        };
        unsafe {
            device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_src, to_dst],
            );
        }

        let pc = PushConstants {
            src_w: src_w as i32,
            src_h: src_h as i32,
            dst_w: dst_w as i32,
            dst_h: dst_h as i32,
            method: method.clamp(0, 15),
            sharpness: clamp01(sharpness),
            strength: clamp01(strength),
            pad0: 0.0,
        };
        let pc_bytes = unsafe {
            std::slice::from_raw_parts(&pc as *const _ as *const u8, std::mem::size_of::<PushConstants>())
        };
        unsafe {
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[self.descriptor_set],
                &[],
            );
            device.cmd_push_constants(
                cb,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                pc_bytes,
            );
            device.cmd_dispatch(cb, (dst_w + 15) / 16, (dst_h + 7) / 8, 1);
        }

        let release_src = vk::ImageMemoryBarrier {
            src_access_mask: vk::AccessFlags::SHADER_READ,
            dst_access_mask: vk::AccessFlags::empty(),
            old_layout: vk::ImageLayout::GENERAL,
            new_layout: vk::ImageLayout::GENERAL,
            src_queue_family_index: compute_family_idx,
            dst_queue_family_index: foreign,
            image: vk::Image::from_raw(src_image),
            subresource_range: vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            },
            ..Default::default()
        };
        let release_dst = vk::ImageMemoryBarrier {
            src_access_mask: vk::AccessFlags::SHADER_WRITE,
            dst_access_mask: vk::AccessFlags::MEMORY_READ,
            old_layout: vk::ImageLayout::GENERAL,
            new_layout: vk::ImageLayout::GENERAL,
            src_queue_family_index: compute_family_idx,
            dst_queue_family_index: foreign,
            image: vk::Image::from_raw(dst_image),
            subresource_range: vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            },
            ..Default::default()
        };
        unsafe {
            device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[release_src, release_dst],
            );
            let _ = device.end_command_buffer(cb);
        }

        let si = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: &cb,
            ..Default::default()
        };
        let ok = unsafe {
            device
                .queue_submit(compute_queue, &[si], vk::Fence::null())
                .is_ok()
        };
        if ok {
            unsafe {
                let _ = device.queue_wait_idle(compute_queue);
            }
        }
        unsafe {
            device.free_command_buffers(command_pool, &[cb]);
            device.destroy_image_view(src_view, None);
            device.destroy_image_view(dst_view, None);
        }
        ok
    }
}

fn clamp01(v: f32) -> f32 {
    if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

// ---------------------------------------------------------------------------
// C ABI for the C++ bridge (gpu_postprocess.cpp).
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LsfgGpuPostConfig {
    pub method: i32,
    pub sharpness: f32,
    pub strength: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LsfgGpuPostImage {
    pub image: u64,
    pub width: u32,
    pub height: u32,
    pub format: i32,
}

#[no_mangle]
pub extern "C" fn lsfg_gpu_post_create() -> *mut GpuPostProcessor {
    Box::into_raw(Box::new(GpuPostProcessor::new()))
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_gpu_post_destroy(ptr: *mut GpuPostProcessor) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_gpu_post_reset(
    ptr: *mut GpuPostProcessor,
    instance_raw: u64,
    device_raw: u64,
) {
    if let Some(p) = ptr.as_mut() {
        p.reset(instance_raw, device_raw);
    }
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_gpu_post_process(
    ptr: *mut GpuPostProcessor,
    instance_raw: u64,
    device_raw: u64,
    compute_queue_raw: u64,
    compute_family_idx: u32,
    command_pool_raw: u64,
    src: *const LsfgGpuPostImage,
    dst: *const LsfgGpuPostImage,
    config: *const LsfgGpuPostConfig,
) -> i32 {
    let Some(p) = ptr.as_mut() else { return 0 };
    let (Some(src), Some(dst), Some(cfg)) = (src.as_ref(), dst.as_ref(), config.as_ref()) else {
        return 0;
    };
    let ok = p.process(
        instance_raw,
        device_raw,
        compute_queue_raw,
        compute_family_idx,
        command_pool_raw,
        src.image,
        src.width,
        src.height,
        src.format,
        dst.image,
        dst.width,
        dst.height,
        dst.format,
        cfg.method,
        cfg.sharpness,
        cfg.strength,
    );
    ok as i32
}