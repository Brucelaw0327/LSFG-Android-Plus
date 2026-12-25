//! Signature-driven Vulkan pipeline for LSFG 4.0, ported from upstream
//! `lsfg-vk-pipeline/src/pipeline.cpp` (930 lines) and the helper functions in
//! `lsfg-vk-helper/src/vkhelper.cpp`.
//!
//! All Vulkan resources are owned with raw `ash::vk` handles and released in
//! `Drop` in dependency order. The caller owns the `ash::Instance` / `ash::Device`
//! and must ensure the queue is idle before dropping the pipeline.

use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::{size_of, transmute};
use std::ptr;

use ash::vk;
use ash::vk::Handle;

use super::pipeline_plan::{self as plan, StagePlan};
use super::signature::{ImageFlag, PassFlag, PipelineSignature};

/// Upstream `lsfgvk::ColorSpace` (`include/lsfg-vk/lsfgvk.hpp:133-142`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum ColorSpace {
    #[default]
    Srgb = 0,
    Hdr10 = 1,
    Scrgb = 2,
    DciP3 = 3,
}

/// Upstream `lsfgvk::TransferFunction` (`include/lsfg-vk/lsfgvk.hpp:147-160`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum TransferFunction {
    #[default]
    Srgb = 0,
    Linear = 1,
    Hdr10Pq = 2,
    Hdr10Hlg = 3,
    ScrgbNl = 4,
    DciP3 = 5,
}

/// Upstream `lsfgvk::ExternalImage` (`pipeline.hpp:24-36`).
///
/// `image` and `memory` refer to the internally created exportable image and
/// its dedicated allocation; ownership stays with [`V4Pipeline`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExternalImage {
    pub extent: vk::Extent2D,
    pub format: vk::Format,
    pub layers: u32,
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
}

/// Upstream `lsfgvk::UniformBuffer` (`pipeline.hpp:39-46`, 24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct UniformBuffer {
    pub timestamp: f32,
    pub iteration: u32,
    pub transfer_function: u32,
    pub color_space: u32,
    pub resolution_inv_scale: f32,
    pub ui_threshold: f32,
}

impl Default for UniformBuffer {
    fn default() -> Self {
        Self {
            timestamp: 0.0,
            iteration: 0,
            transfer_function: 0,
            color_space: 0,
            resolution_inv_scale: 1.0,
            ui_threshold: 0.5,
        }
    }
}

/// Upstream `lsfgvk::PushConstants` (`pipeline.hpp:49-53`, 12 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PushConstants {
    pub special_flag: u32,
    pub subiteration: u32,
    pub special_flag2: u32,
}

/// Parameters passed to the `Pipeline` constructor (`pipeline.cpp:52-68`).
#[derive(Clone, Copy, Debug)]
pub struct V4PipelineConfig {
    pub extent: vk::Extent2D,
    pub flow: f32,
    pub perf: bool,
    pub hbd: u8,
    pub iters: u32,
    pub color_space: ColorSpace,
    pub transfer_function: TransferFunction,
    /// When false, external input/output images are ordinary allocations that
    /// the caller copies to/from (used by the Android AHB C ABI, where the
    /// caller owns AHBs instead of importing OPAQUE_FD exports).
    pub exportable_external: bool,
}

/// Borrowed Vulkan context for constructing a [`V4Pipeline`].
pub struct V4PipelineContext<'a> {
    pub instance: &'a ash::Instance,
    pub device: &'a ash::Device,
    pub physical_device: vk::PhysicalDevice,
    pub queue: vk::Queue,
    pub queue_family_index: u32,
    /// Driver pipeline cache shared by all contexts and persisted by core::Device.
    pub pipeline_cache: vk::PipelineCache,
}

/// SPIR-V shader table mirroring upstream `ShaderLibrary::shader(name, perf)`.
///
/// LSFG 4.0 shaders live in `base`; quality/performance maps are supported for
/// completeness. For `HbdVariant` shaders the pipeline looks up
/// `format!("{name}{hbd}")` (upstream `pipeline.cpp:540-544`).
#[derive(Clone, Debug, Default)]
pub struct V4ShaderLibrary {
    base: HashMap<String, Vec<u8>>,
    quality: HashMap<String, Vec<u8>>,
    performance: HashMap<String, Vec<u8>>,
}

impl V4ShaderLibrary {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_base(&mut self, name: impl Into<String>, spirv: Vec<u8>) {
        self.base.insert(name.into(), spirv);
    }

    pub fn insert_quality(&mut self, name: impl Into<String>, spirv: Vec<u8>) {
        self.quality.insert(name.into(), spirv);
    }

    pub fn insert_performance(&mut self, name: impl Into<String>, spirv: Vec<u8>) {
        self.performance.insert(name.into(), spirv);
    }

    /// Build from the map produced by `lsfg_shader::extract_v4_shaders`.
    ///
    /// Keys beginning with `half/` are stripped when `half_precision` is true;
    /// the other precision's keys are ignored.
    pub fn from_extracted(map: HashMap<String, Vec<u8>>, half_precision: bool) -> Self {
        let mut lib = Self::new();
        for (name, spirv) in map {
            if half_precision {
                if let Some(stripped) = name.strip_prefix("half/") {
                    lib.insert_base(stripped.to_owned(), spirv);
                }
            } else if !name.starts_with("half/") {
                lib.insert_base(name, spirv);
            }
        }
        lib
    }

    /// Upstream `ShaderLibrary::shader(name, perf)` (`library.hpp:51-57`).
    pub fn shader(&self, name: &str, perf: bool) -> Option<&[u8]> {
        self.base
            .get(name)
            .or_else(|| {
                if perf {
                    self.performance.get(name)
                } else {
                    self.quality.get(name)
                }
            })
            .map(Vec::as_slice)
    }
}

/// Name of the shader resource looked up for a signature shader entry.
#[must_use]
pub fn shader_resource_name(name: &str, hbd_variant: bool, hbd: u8) -> String {
    if hbd_variant {
        format!("{name}{hbd}")
    } else {
        name.to_owned()
    }
}

/// RAII guard for temporary `VkShaderModule`s created during pipeline build.
struct ShaderModules<'a> {
    device: &'a ash::Device,
    modules: Vec<vk::ShaderModule>,
}

impl Drop for ShaderModules<'_> {
    fn drop(&mut self) {
        for &module in &self.modules {
            unsafe { self.device.destroy_shader_module(module, None) };
        }
    }
}

/// `vkCmdPipelineBarrier2` / `vkCmdPipelineBarrier2KHR` function pointer.
type CmdBarrier2Fn = unsafe extern "system" fn(vk::CommandBuffer, *const c_void);

unsafe fn load_barrier2(instance: &ash::Instance, device: &ash::Device) -> Result<CmdBarrier2Fn, String> {
    for name in [c"vkCmdPipelineBarrier2", c"vkCmdPipelineBarrier2KHR"] {
        let addr = instance.get_device_proc_addr(device.handle(), name.as_ptr());
        if addr.is_some() {
            return Ok(transmute::<vk::PFN_vkVoidFunction, CmdBarrier2Fn>(addr));
        }
    }
    Err("vkCmdPipelineBarrier2 / vkCmdPipelineBarrier2KHR is not available on this device".into())
}

struct SubImageResource {
    image: vk::Image,
    view: vk::ImageView,
    /// `align_up(get_image_memory_requirements(image).size, alignment)`.
    aligned_size: u64,
}

struct ImageResource {
    external: bool,
    /// `arrayLayers` of the created `VkImage`s (`signature.count` for single-subimage images).
    layers: u32,
    subimages: Vec<SubImageResource>,
}

/// Signature-driven LSFG 4.0 Vulkan pipeline.
pub struct V4Pipeline {
    device: ash::Device,
    cmd_barrier2: CmdBarrier2Fn,

    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,

    images: Vec<ImageResource>,
    external_inputs: Vec<ExternalImage>,
    external_outputs: Vec<ExternalImage>,
    external_allocations: Vec<vk::DeviceMemory>,
    allocations: [Option<vk::DeviceMemory>; 2],

    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    uniform_buffer: vk::Buffer,
    uniform_memory: vk::DeviceMemory,
    mapped_buffer: *mut UniformBuffer,
    samplers: [vk::Sampler; 3],

    /// Signature shader name -> compute pipeline.
    pipelines: Vec<(String, vk::Pipeline)>,
    stages: Vec<StagePlan>,

    command_pool: vk::CommandPool,
    cmdbufs: Vec<vk::CommandBuffer>,
    trans_cmdbufs: HashMap<u64, vk::CommandBuffer>,
}

// The mapped uniform buffer pointer refers to Vulkan device memory; all access
// to a `V4Pipeline` is serialized by the C ABI's global state mutex.
unsafe impl Send for V4Pipeline {}

impl V4Pipeline {
    /// Construct the pipeline from a signature, SPIR-V shader table and config.
    ///
    /// Mirrors `Pipeline::Pipeline` (`pipeline.cpp:52-862`) end to end.
    pub fn new(
        ctx: &V4PipelineContext<'_>,
        library: &V4ShaderLibrary,
        signature: &PipelineSignature,
        config: V4PipelineConfig,
    ) -> Result<Self, String> {
        let cmd_barrier2 = unsafe { load_barrier2(ctx.instance, ctx.device)? };
        let mut pipeline = Self {
            device: ctx.device.clone(),
            cmd_barrier2,
            descriptor_set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            images: Vec::new(),
            external_inputs: Vec::new(),
            external_outputs: Vec::new(),
            external_allocations: Vec::new(),
            allocations: [None, None],
            descriptor_pool: vk::DescriptorPool::null(),
            descriptor_set: vk::DescriptorSet::null(),
            uniform_buffer: vk::Buffer::null(),
            uniform_memory: vk::DeviceMemory::null(),
            mapped_buffer: ptr::null_mut(),
            samplers: [vk::Sampler::null(); 3],
            pipelines: Vec::new(),
            stages: Vec::new(),
            command_pool: vk::CommandPool::null(),
            cmdbufs: Vec::new(),
            trans_cmdbufs: HashMap::new(),
        };
        pipeline.build(ctx, library, signature, config)?;
        Ok(pipeline)
    }

    /// Upstream `getExternalInputs()` (`pipeline.hpp:91-93`).
    pub fn external_inputs(&self) -> &[ExternalImage] {
        &self.external_inputs
    }

    /// Upstream `getExternalOutputs()` (`pipeline.hpp:96-98`).
    pub fn external_outputs(&self) -> &[ExternalImage] {
        &self.external_outputs
    }

    /// Upstream `getMappedBuffer()` (`pipeline.hpp:101-103`).
    pub fn mapped_buffer(&self) -> &UniformBuffer {
        assert!(!self.mapped_buffer.is_null(), "uniform buffer is not mapped");
        unsafe { &*self.mapped_buffer }
    }

    /// Mutable access to the mapped uniform buffer (e.g. `iteration` updates).
    pub fn mapped_buffer_mut(&mut self) -> &mut UniformBuffer {
        assert!(!self.mapped_buffer.is_null(), "uniform buffer is not mapped");
        unsafe { &mut *self.mapped_buffer }
    }

    /// Upstream `getCmdbufs()` (`pipeline.hpp:106-108`).
    pub fn cmdbufs(&self) -> &[vk::CommandBuffer] {
        &self.cmdbufs
    }

    /// Full read/write image barriers for every pipeline image, used to flush
    /// image caches across queue submissions on tile-based mobile GPUs.
    pub fn full_image_barriers(&self) -> Vec<vk::ImageMemoryBarrier2<'static>> {
        let mut out = Vec::new();
        for image in &self.images {
            let layers = image.layers;
            for sub in &image.subimages {
                out.push(vk::ImageMemoryBarrier2 {
                    src_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
                    src_access_mask: vk::AccessFlags2::MEMORY_WRITE,
                    dst_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
                    dst_access_mask: vk::AccessFlags2::MEMORY_READ,
                    old_layout: vk::ImageLayout::GENERAL,
                    new_layout: vk::ImageLayout::GENERAL,
                    image: sub.image,
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        level_count: 1,
                        layer_count: layers,
                        ..Default::default()
                    },
                    ..Default::default()
                });
            }
        }
        out
    }

    /// Planned execution stages (for inspection / testing).
    pub fn stages(&self) -> &[StagePlan] {
        &self.stages
    }

    /// Upstream `buildTransCmdbuf()` (`pipeline.cpp:864-930`).
    pub fn build_trans_cmdbuf(
        &mut self,
        device: &ash::Device,
        iteration: u32,
        index: u32,
        total: u32,
    ) -> Result<vk::CommandBuffer, String> {
        let (persist, key) = plan::trans_cmdbuf_key(index, total);
        let cmdbuf = if let Some(&cmdbuf) = self.trans_cmdbufs.get(&key) {
            if persist {
                return Ok(cmdbuf);
            }
            // Non-persistent buffers are re-recorded on every present; the
            // caller waits on the previous frame's fence before calling here.
            unsafe {
                device
                    .reset_command_buffer(cmdbuf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| format!("reset_command_buffer (trans) failed: {e:?}"))?;
            }
            cmdbuf
        } else {
            unsafe { allocate_command_buffer(device, self.command_pool)? }
        };
        let usage = if persist {
            vk::CommandBufferUsageFlags::SIMULTANEOUS_USE
        } else {
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
        };
        unsafe {
            device
                .begin_command_buffer(
                    cmdbuf,
                    &vk::CommandBufferBeginInfo {
                        flags: usage,
                        ..Default::default()
                    },
                )
                .map_err(|e| format!("begin_command_buffer (trans) failed: {e:?}"))?;

            let before = vk::BufferMemoryBarrier2 {
                src_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access_mask: vk::AccessFlags2::UNIFORM_READ,
                dst_stage_mask: vk::PipelineStageFlags2::TRANSFER,
                dst_access_mask: vk::AccessFlags2::TRANSFER_WRITE,
                buffer: self.uniform_buffer,
                size: 4,
                ..Default::default()
            };
            let dep_before = vk::DependencyInfo {
                buffer_memory_barrier_count: 1,
                p_buffer_memory_barriers: &before,
                ..Default::default()
            };
            (self.cmd_barrier2)(cmdbuf, &dep_before as *const _ as *const c_void);

            // Upstream writes only the first 4 bytes (the timestamp), which
            // schedules the interpolation position for this generated frame.
            let timestamp = (index + 1) as f32 / (total + 1) as f32;
            device.cmd_update_buffer(cmdbuf, self.uniform_buffer, 0, &timestamp.to_ne_bytes());

            let after = vk::BufferMemoryBarrier2 {
                src_stage_mask: vk::PipelineStageFlags2::TRANSFER,
                src_access_mask: vk::AccessFlags2::TRANSFER_WRITE,
                dst_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access_mask: vk::AccessFlags2::UNIFORM_READ,
                buffer: self.uniform_buffer,
                size: 4,
                ..Default::default()
            };
            let dep_after = vk::DependencyInfo {
                buffer_memory_barrier_count: 1,
                p_buffer_memory_barriers: &after,
                ..Default::default()
            };
            (self.cmd_barrier2)(cmdbuf, &dep_after as *const _ as *const c_void);

            device
                .end_command_buffer(cmdbuf)
                .map_err(|e| format!("end_command_buffer (trans) failed: {e:?}"))?;
        }

        let _ = iteration; // Upstream sets UniformBuffer::iteration but only uploads timestamp.
        self.trans_cmdbufs.insert(key, cmdbuf);
        Ok(cmdbuf)
    }

    fn build(
        &mut self,
        ctx: &V4PipelineContext<'_>,
        library: &V4ShaderLibrary,
        signature: &PipelineSignature,
        config: V4PipelineConfig,
    ) -> Result<(), String> {
        let device = ctx.device;

        // 1. Descriptor set layout & pipeline layout (pipeline.cpp:79-138).
        let layout_plan = plan::build_descriptor_layout_plan(signature);
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = layout_plan
            .bindings
            .iter()
            .map(|b| vk::DescriptorSetLayoutBinding {
                binding: b.binding,
                descriptor_type: match b.ty {
                    plan::DescriptorKind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
                    plan::DescriptorKind::Sampler => vk::DescriptorType::SAMPLER,
                    plan::DescriptorKind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
                    plan::DescriptorKind::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
                },
                descriptor_count: b.descriptor_count,
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                ..Default::default()
            })
            .collect();
        let descriptor_set_layout = unsafe {
            device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo {
                        flags: vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL,
                        binding_count: bindings.len() as u32,
                        p_bindings: bindings.as_ptr(),
                        ..Default::default()
                    },
                    None,
                )
                .map_err(|e| format!("create_descriptor_set_layout failed: {e:?}"))?
        };
        self.descriptor_set_layout = descriptor_set_layout;
        let push_constant_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: size_of::<PushConstants>() as u32,
        };
        self.pipeline_layout = unsafe {
            device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo {
                        set_layout_count: 1,
                        p_set_layouts: &descriptor_set_layout,
                        push_constant_range_count: 1,
                        p_push_constant_ranges: &push_constant_range,
                        ..Default::default()
                    },
                    None,
                )
                .map_err(|e| format!("create_pipeline_layout failed: {e:?}"))?
        };

        // 2. Create images (pipeline.cpp:140-271).
        let image_plans = plan::plan_images(signature, config.extent, config.flow, config.hbd);
        let mut alignment = 1u64;
        let mut types = u32::MAX;
        let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;

        for (image_idx, image_plan) in image_plans.iter().enumerate() {
            let sig = &signature.images[image_idx];
            let external = sig
                .flags
                .intersects(ImageFlag::ExternalInput | ImageFlag::ExternalOutput);
            let is_input = sig.flags.contains(ImageFlag::ExternalInput);
            let layers = image_plan.subimages[0].layers;
            self.images.push(ImageResource {
                external,
                layers,
                subimages: Vec::with_capacity(image_plan.subimages.len()),
            });

            for sub_plan in &image_plan.subimages {
                let image_usage = if sub_plan.external {
                    usage
                        | if is_input {
                            vk::ImageUsageFlags::TRANSFER_DST
                        } else {
                            vk::ImageUsageFlags::TRANSFER_SRC
                        }
                } else {
                    usage
                };
                let image = unsafe {
                    create_image(
                        device,
                        sub_plan.extent,
                        image_plan.format,
                        sub_plan.layers,
                        image_usage,
                        sub_plan.external && config.exportable_external,
                    )?
                };
                // Register the image immediately so Drop frees it on any error.
                self.images[image_idx].subimages.push(SubImageResource {
                    image,
                    view: vk::ImageView::null(),
                    aligned_size: 0,
                });

                if sub_plan.external && config.exportable_external {
                    let requirements = unsafe { device.get_image_memory_requirements(image) };
                    let export_info = vk::ExportMemoryAllocateInfo {
                        handle_types: vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
                        ..Default::default()
                    };
                    let dedicated_info = vk::MemoryDedicatedAllocateInfo {
                        p_next: &export_info as *const _ as *const c_void,
                        image,
                        ..Default::default()
                    };
                    let memory = unsafe {
                        allocate_memory(
                            ctx.instance,
                            device,
                            ctx.physical_device,
                            requirements.size,
                            requirements.memory_type_bits,
                            false,
                            &dedicated_info as *const _ as *const c_void,
                        )?
                    };
                    unsafe {
                        device
                            .bind_image_memory(image, memory, 0)
                            .map_err(|e| format!("bind_image_memory (external) failed: {e:?}"))?;
                    }
                    let ext = ExternalImage {
                        extent: sub_plan.extent,
                        format: image_plan.format,
                        layers: sub_plan.layers,
                        image,
                        memory,
                    };
                    if is_input {
                        self.external_inputs.push(ext);
                    } else {
                        self.external_outputs.push(ext);
                    }
                    self.external_allocations.push(memory);
                    break; // There can only be one image
                } else if sub_plan.external {
                    let ext = ExternalImage {
                        extent: sub_plan.extent,
                        format: image_plan.format,
                        layers: sub_plan.layers,
                        image,
                        memory: vk::DeviceMemory::null(),
                    };
                    if is_input {
                        self.external_inputs.push(ext);
                    } else {
                        self.external_outputs.push(ext);
                    }
                    break; // There can only be one image
                }
            }

            // Gather memory requirements and common alignment / memory type bits.
            for sub in &mut self.images[image_idx].subimages {
                let requirements = unsafe { device.get_image_memory_requirements(sub.image) };
                if external && config.exportable_external {
                    break; // External images have dedicated allocations
                }
                alignment = alignment.max(requirements.alignment);
                types &= requirements.memory_type_bits;
                sub.aligned_size = requirements.size;
            }
        }

        if types == 0 {
            return Err("No compatible memory type found for pipeline images".into());
        }

        // 3. Pack images into two allocations (pipeline.cpp:273-394).
        let subimage_aligned_sizes: Vec<Vec<u64>> = self
            .images
            .iter()
            .map(|img| {
                if img.external && config.exportable_external {
                    Vec::new()
                } else {
                    img.subimages
                        .iter()
                        .map(|s| plan::align_up(s.aligned_size, alignment))
                        .collect()
                }
            })
            .collect();
        let allocation_plans = plan::plan_allocations(signature, &subimage_aligned_sizes, alignment);
        // `plan_allocations` aligns each subimage size to the final `alignment`
        // computed above, so update subimage sizes to the plan's values.
        for (img, sizes) in self.images.iter_mut().zip(&subimage_aligned_sizes) {
            if !(img.external && config.exportable_external) {
                for (sub, &size) in img.subimages.iter_mut().zip(sizes) {
                    sub.aligned_size = size;
                }
            }
        }
        for (alloc_idx, alloc_plan) in allocation_plans.iter().enumerate() {
            if alloc_plan.segments.is_empty() {
                continue;
            }
            let memory = unsafe {
                allocate_memory(
                    ctx.instance,
                    device,
                    ctx.physical_device,
                    alloc_plan.size,
                    types,
                    false,
                    ptr::null(),
                )?
            };
            self.allocations[alloc_idx] = Some(memory);
            for segment in &alloc_plan.segments {
                let image = &self.images[segment.image_idx];
                for (i, sub) in image.subimages.iter().enumerate() {
                    let subsegment = &segment.subsegments[i];
                    unsafe {
                        device
                            .bind_image_memory(
                                sub.image,
                                memory,
                                segment.offset + subsegment.offset,
                            )
                            .map_err(|e| format!("bind_image_memory failed: {e:?}"))?;
                    }
                }
            }
        }

        if !config.exportable_external {
            // `plan_allocations` reserves dedicated allocations for external
            // images; bind ordinary (non-exportable) device memory for them.
            for ext in self.external_inputs.iter_mut().chain(self.external_outputs.iter_mut()) {
                let requirements = unsafe { device.get_image_memory_requirements(ext.image) };
                let memory = unsafe {
                    allocate_memory(
                        ctx.instance,
                        device,
                        ctx.physical_device,
                        requirements.size,
                        requirements.memory_type_bits,
                        false,
                        ptr::null(),
                    )?
                };
                unsafe {
                    device
                        .bind_image_memory(ext.image, memory, 0)
                        .map_err(|e| format!("bind_image_memory (external) failed: {e:?}"))?;
                }
                ext.memory = memory;
                self.external_allocations.push(memory);
            }
        }

        // 4. Image views (pipeline.cpp:396-411).
        for (image_idx, image_plan) in image_plans.iter().enumerate() {
            let image = &mut self.images[image_idx];
            for (i, sub) in image.subimages.iter_mut().enumerate() {
                let layers = image_plan.subimages[i].layers;
                sub.view = unsafe { create_image_view(device, sub.image, image_plan.format, layers)? };
            }
        }

        // 5. Descriptor set, uniform buffer and samplers (pipeline.cpp:413-536).
        let descriptor_pool = unsafe {
            descriptor_pool(
                device,
                layout_plan.sampled_image_count,
                layout_plan.storage_image_count,
            )?
        };
        self.descriptor_pool = descriptor_pool;
        self.descriptor_set = unsafe {
            let infos = [descriptor_set_layout];
            device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo {
                        descriptor_pool,
                        descriptor_set_count: 1,
                        p_set_layouts: infos.as_ptr(),
                        ..Default::default()
                    },
                )
                .map_err(|e| format!("allocate_descriptor_sets failed: {e:?}"))?
                .first()
                .copied()
                .ok_or_else(|| "allocate_descriptor_sets returned no set".to_owned())?
        };

        let initial_uniform = UniformBuffer {
            transfer_function: config.transfer_function as u32,
            color_space: config.color_space as u32,
            resolution_inv_scale: 1.0 / config.flow,
            ui_threshold: 0.5,
            ..Default::default()
        };
        let (uniform_buffer, uniform_memory, mapped) = unsafe {
            create_uniform_buffer(
                ctx.instance,
                device,
                ctx.physical_device,
                &initial_uniform,
            )?
        };
        self.uniform_buffer = uniform_buffer;
        self.uniform_memory = uniform_memory;
        self.mapped_buffer = mapped;

        for (i, (mode, compare, white)) in [
            (vk::SamplerAddressMode::CLAMP_TO_BORDER, vk::CompareOp::NEVER, false),
            (vk::SamplerAddressMode::CLAMP_TO_BORDER, vk::CompareOp::NEVER, true),
            (vk::SamplerAddressMode::CLAMP_TO_EDGE, vk::CompareOp::ALWAYS, false),
        ]
        .into_iter()
        .enumerate()
        {
            self.samplers[i] = unsafe { create_sampler(device, mode, compare, white)? };
        }

        let buffer_info = vk::DescriptorBufferInfo {
            buffer: uniform_buffer,
            offset: 0,
            range: vk::WHOLE_SIZE,
        };
        let sampler_infos: Vec<vk::DescriptorImageInfo> = self
            .samplers
            .iter()
            .map(|&sampler| vk::DescriptorImageInfo {
                sampler,
                ..Default::default()
            })
            .collect();
        let mut write_infos: Vec<vk::WriteDescriptorSet> =
            Vec::with_capacity(4 + signature.descriptors.len());
        write_infos.push(vk::WriteDescriptorSet {
            dst_set: self.descriptor_set,
            dst_binding: 0,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
            p_buffer_info: &buffer_info,
            ..Default::default()
        });
        for (i, sampler_info) in sampler_infos.iter().enumerate() {
            write_infos.push(vk::WriteDescriptorSet {
                dst_set: self.descriptor_set,
                dst_binding: (i + 1) as u32,
                descriptor_count: 1,
                descriptor_type: vk::DescriptorType::SAMPLER,
                p_image_info: sampler_info,
                ..Default::default()
            });
        }
        // Keep all DescriptorImageInfo arrays alive until update_descriptor_sets returns.
        let image_infos_2d: Vec<Vec<vk::DescriptorImageInfo>> = signature
            .descriptors
            .iter()
            .map(|desc| {
                let mut infos = Vec::new();
                for &resource_idx in &desc.resources {
                    for sub in &self.images[resource_idx].subimages {
                        infos.push(vk::DescriptorImageInfo {
                            image_view: sub.view,
                            image_layout: vk::ImageLayout::GENERAL,
                            ..Default::default()
                        });
                    }
                }
                infos
            })
            .collect();
        for (i, desc) in signature.descriptors.iter().enumerate() {
            let infos = &image_infos_2d[i];
            write_infos.push(vk::WriteDescriptorSet {
                dst_set: self.descriptor_set,
                dst_binding: (4 + i) as u32,
                descriptor_count: infos.len() as u32,
                descriptor_type: match desc.ty {
                    super::signature::BindingType::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
                    super::signature::BindingType::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
                },
                p_image_info: infos.as_ptr(),
                ..Default::default()
            });
        }
        unsafe { device.update_descriptor_sets(&write_infos, &[]) };

        // 6. Compute pipelines (pipeline.cpp:538-590). Use the driver cache
        // owned by core::Device so compiled pipelines are persisted to disk
        // instead of being recompiled synchronously on every session start.
        let mut shader_modules = ShaderModules {
            device,
            modules: Vec::with_capacity(signature.shaders.len()),
        };
        let mut create_infos = Vec::with_capacity(signature.shaders.len());
        for &(name, variant) in &signature.shaders {
            let name2 = shader_resource_name(name, variant, config.hbd);
            let spirv = library
                .shader(&name2, config.perf)
                .ok_or_else(|| format!("Unable to find shader '{name2}' in shader library"))?;
            let module = unsafe { create_shader_module(device, spirv)? };
            shader_modules.modules.push(module);
            create_infos.push(vk::ComputePipelineCreateInfo {
                stage: vk::PipelineShaderStageCreateInfo {
                    stage: vk::ShaderStageFlags::COMPUTE,
                    module,
                    p_name: c"main".as_ptr(),
                    ..Default::default()
                },
                layout: self.pipeline_layout,
                ..Default::default()
            });
        }
        let created_pipelines = unsafe {
            device.create_compute_pipelines(ctx.pipeline_cache, &create_infos, None)
        };
        drop(shader_modules);
        let created_pipelines = match created_pipelines {
            Ok(pipelines) => pipelines,
            Err((pipelines, result)) => {
                for &p in &pipelines {
                    unsafe { device.destroy_pipeline(p, None) };
                }
                return Err(format!("create_compute_pipelines failed: {result:?}"));
            }
        };
        for (i, &(name, _)) in signature.shaders.iter().enumerate() {
            self.pipelines.push((name.to_owned(), created_pipelines[i]));
        }

        // 7. Build stage plan (pipeline.cpp:592-643).
        self.stages = plan::build_stage_plan(signature, config.extent, config.flow, config.iters);

        // 8. Command pool & initial layout transition (pipeline.cpp:645-691).
        self.command_pool = unsafe {
            device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo {
                        flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                        queue_family_index: ctx.queue_family_index,
                        ..Default::default()
                    },
                    None,
                )
                .map_err(|e| format!("create_command_pool failed: {e:?}"))?
        };
        let mut barriers: Vec<vk::ImageMemoryBarrier2<'static>> = Vec::new();
        for image in &self.images {
            let layers = image.layers;
            for sub in &image.subimages {
                barriers.push(vk::ImageMemoryBarrier2 {
                    src_stage_mask: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    dst_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::GENERAL,
                    image: sub.image,
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        level_count: 1,
                        layer_count: layers,
                        ..Default::default()
                    },
                    ..Default::default()
                });
            }
        }
        let layout_cmdbuf = unsafe { allocate_command_buffer(device, self.command_pool)? };
        unsafe {
            device
                .begin_command_buffer(
                    layout_cmdbuf,
                    &vk::CommandBufferBeginInfo {
                        flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
                        ..Default::default()
                    },
                )
                .map_err(|e| format!("begin_command_buffer (layout) failed: {e:?}"))?;
            self.emit_image_barriers(layout_cmdbuf, &barriers);
            device
                .end_command_buffer(layout_cmdbuf)
                .map_err(|e| format!("end_command_buffer (layout) failed: {e:?}"))?;

            let fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("create_fence failed: {e:?}"))?;
            let submit = [vk::SubmitInfo {
                command_buffer_count: 1,
                p_command_buffers: &layout_cmdbuf,
                ..Default::default()
            }];
            device
                .queue_submit(ctx.queue, &submit, fence)
                .map_err(|e| format!("queue_submit (layout) failed: {e:?}"))?;
            let wait = device.wait_for_fences(&[fence], true, 1_000_000_000);
            device.destroy_fence(fence, None);
            device.free_command_buffers(self.command_pool, &[layout_cmdbuf]);
            wait.map_err(|e| format!("Failed to wait for image layout transition fence: {e:?}"))?;
        }

        // 9. Record command buffers (pipeline.cpp:693-860).
        let cmdbuf_count = signature.split_indices.len() + 1;
        self.cmdbufs = unsafe {
            device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo {
                        command_pool: self.command_pool,
                        level: vk::CommandBufferLevel::PRIMARY,
                        command_buffer_count: cmdbuf_count as u32,
                        ..Default::default()
                    },
                )
                .map_err(|e| format!("allocate_command_buffers failed: {e:?}"))?
        };
        for &cmdbuf in &self.cmdbufs {
            unsafe {
                device
                    .begin_command_buffer(
                        cmdbuf,
                        &vk::CommandBufferBeginInfo {
                            flags: vk::CommandBufferUsageFlags::SIMULTANEOUS_USE,
                            ..Default::default()
                        },
                    )
                    .map_err(|e| format!("begin_command_buffer failed: {e:?}"))?;
                device.cmd_bind_descriptor_sets(
                    cmdbuf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline_layout,
                    0,
                    &[self.descriptor_set],
                    &[],
                );
            }
        }

        let mut current_stage_index = 0usize;
        let mut current_stage_bound = if signature.split_indices.is_empty() {
            signature.passes.len()
        } else {
            signature.split_indices[0]
        };
        let mut stage_barriers: HashMap<vk::Image, vk::ImageMemoryBarrier2<'static>> = HashMap::new();
        let mut barrier_vector: Vec<vk::ImageMemoryBarrier2<'static>> = Vec::with_capacity(16);

        for (i, stage) in self.stages.iter().enumerate() {
            if i == current_stage_bound {
                current_stage_index += 1;
                current_stage_bound = if current_stage_index < signature.split_indices.len() {
                    signature.split_indices[current_stage_index]
                } else {
                    signature.passes.len()
                };
            }
            let cmdbuf = self.cmdbufs[current_stage_index];

            // Prefix barriers for this stage's inputs and outputs. This merges
            // into the suffix barriers left by the previous stage: existing
            // entries keep their src access (e.g. SHADER_WRITE) and only get
            // their dst access updated, matching upstream pipeline.cpp.
            for &image_idx in &stage.sampled_images {
                self.add_stage_barrier(
                    &mut stage_barriers,
                    image_idx,
                    vk::AccessFlags2::NONE,
                    vk::AccessFlags2::SHADER_READ,
                );
            }
            for &image_idx in &stage.storage_images {
                self.add_stage_barrier(
                    &mut stage_barriers,
                    image_idx,
                    vk::AccessFlags2::NONE,
                    vk::AccessFlags2::SHADER_WRITE,
                );
            }
            barrier_vector.clear();
            barrier_vector.extend(stage_barriers.values().copied());
            unsafe { self.emit_image_barriers(cmdbuf, &barrier_vector) };
            stage_barriers.clear();

            for substage in &stage.substages {
                let &pipeline = self
                    .pipelines
                    .iter()
                    .find(|(name, _)| name == substage.shader)
                    .map(|(_, p)| p)
                    .ok_or_else(|| format!("Missing compute pipeline for shader '{}'", substage.shader))?;
                unsafe { device.cmd_bind_pipeline(cmdbuf, vk::PipelineBindPoint::COMPUTE, pipeline) };
                for si in &substage.subiterations {
                    if si.skip {
                        continue;
                    }
                    let push = PushConstants {
                        special_flag: u32::from(si.flags.contains(PassFlag::Special)),
                        subiteration: si.iteration_index,
                        special_flag2: u32::from(si.flags.contains(PassFlag::Special2)),
                    };
                    let push_bytes = unsafe {
                        std::slice::from_raw_parts(
                            &push as *const _ as *const u8,
                            size_of::<PushConstants>(),
                        )
                    };
                    unsafe {
                        device.cmd_push_constants(
                            cmdbuf,
                            self.pipeline_layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            push_bytes,
                        );
                        device.cmd_dispatch(cmdbuf, si.dispatch.width, si.dispatch.height, 1);
                    }
                }
            }

            // Suffix barriers for the next stage. They stay queued in
            // `stage_barriers` and are emitted at the start of the next stage
            // (merged with that stage's prefix barrier), exactly like upstream.
            for &image_idx in &stage.sampled_images {
                self.set_stage_barrier(
                    &mut stage_barriers,
                    image_idx,
                    vk::AccessFlags2::SHADER_READ,
                    vk::AccessFlags2::SHADER_READ,
                );
            }
            for &image_idx in &stage.storage_images {
                self.set_stage_barrier(
                    &mut stage_barriers,
                    image_idx,
                    vk::AccessFlags2::SHADER_WRITE,
                    vk::AccessFlags2::SHADER_READ,
                );
            }
            // Skip barriers on switch between command buffers; the
            // inter-submit barrier_cmd flushes all images there.
            if i + 1 == current_stage_bound {
                stage_barriers.clear();
            }
        }

        for &cmdbuf in &self.cmdbufs {
            unsafe {
                device
                    .end_command_buffer(cmdbuf)
                    .map_err(|e| format!("end_command_buffer failed: {e:?}"))?;
            }
        }

        Ok(())
    }

    fn add_stage_barrier(
        &self,
        barriers: &mut HashMap<vk::Image, vk::ImageMemoryBarrier2<'static>>,
        image_idx: usize,
        src_access: vk::AccessFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        let image = &self.images[image_idx];
        let layers = image.layers;
        for sub in &image.subimages {
            if let Some(barrier) = barriers.get_mut(&sub.image) {
                barrier.dst_access_mask = dst_access;
                continue;
            }
            barriers.insert(
                sub.image,
                vk::ImageMemoryBarrier2 {
                    src_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access_mask: src_access,
                    dst_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access_mask: dst_access,
                    old_layout: vk::ImageLayout::GENERAL,
                    new_layout: vk::ImageLayout::GENERAL,
                    image: sub.image,
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        level_count: 1,
                        layer_count: layers,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            );
        }
    }

    /// Overwrite a queued suffix barrier (upstream uses `operator[]`
    /// assignment for the next stage's barriers, also when an image is both
    /// sampled and storage in the same stage).
    fn set_stage_barrier(
        &self,
        barriers: &mut HashMap<vk::Image, vk::ImageMemoryBarrier2<'static>>,
        image_idx: usize,
        src_access: vk::AccessFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        let image = &self.images[image_idx];
        let layers = image.layers;
        for sub in &image.subimages {
            barriers.insert(
                sub.image,
                vk::ImageMemoryBarrier2 {
                    src_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access_mask: src_access,
                    dst_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access_mask: dst_access,
                    old_layout: vk::ImageLayout::GENERAL,
                    new_layout: vk::ImageLayout::GENERAL,
                    image: sub.image,
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        level_count: 1,
                        layer_count: layers,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            );
        }
    }

    /// Call `vkCmdPipelineBarrier2` through the dynamically loaded entry point.
    unsafe fn emit_image_barriers(
        &self,
        cmdbuf: vk::CommandBuffer,
        barriers: &[vk::ImageMemoryBarrier2<'_>],
    ) {
        if barriers.is_empty() {
            return;
        }
        let dep = vk::DependencyInfo {
            image_memory_barrier_count: barriers.len() as u32,
            p_image_memory_barriers: barriers.as_ptr(),
            ..Default::default()
        };
        (self.cmd_barrier2)(cmdbuf, &dep as *const _ as *const c_void);
    }
}

impl Drop for V4Pipeline {
    fn drop(&mut self) {
        unsafe {
            let dev = &self.device;
            if !self.mapped_buffer.is_null() {
                dev.unmap_memory(self.uniform_memory);
                self.mapped_buffer = ptr::null_mut();
            }
            // Descriptor sets are implicitly freed by destroying their pool.
            if !self.descriptor_pool.is_null() {
                dev.destroy_descriptor_pool(self.descriptor_pool, None);
            }
            if !self.uniform_buffer.is_null() {
                dev.destroy_buffer(self.uniform_buffer, None);
            }
            if !self.uniform_memory.is_null() {
                dev.free_memory(self.uniform_memory, None);
            }
            for &sampler in &self.samplers {
                if !sampler.is_null() {
                    dev.destroy_sampler(sampler, None);
                }
            }
            for &(_, pipeline) in &self.pipelines {
                if !pipeline.is_null() {
                    dev.destroy_pipeline(pipeline, None);
                }
            }
            if !self.pipeline_layout.is_null() {
                dev.destroy_pipeline_layout(self.pipeline_layout, None);
            }
            if !self.descriptor_set_layout.is_null() {
                dev.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            }
            for image in &self.images {
                for sub in &image.subimages {
                    if !sub.view.is_null() {
                        dev.destroy_image_view(sub.view, None);
                    }
                    if !sub.image.is_null() {
                        dev.destroy_image(sub.image, None);
                    }
                }
            }
            for &memory in &self.external_allocations {
                if !memory.is_null() {
                    dev.free_memory(memory, None);
                }
            }
            for memory in self.allocations.iter().flatten() {
                if !memory.is_null() {
                    dev.free_memory(*memory, None);
                }
            }
            // Destroying the command pool implicitly frees all command buffers.
            if !self.command_pool.is_null() {
                dev.destroy_command_pool(self.command_pool, None);
            }
        }
    }
}

unsafe fn create_shader_module(device: &ash::Device, spirv: &[u8]) -> Result<vk::ShaderModule, String> {
    if spirv.len() % 4 != 0 || spirv.is_empty() {
        return Err(format!("Invalid SPIR-V bytecode length {}", spirv.len()));
    }
    device
        .create_shader_module(
            &vk::ShaderModuleCreateInfo {
                code_size: spirv.len(),
                p_code: spirv.as_ptr().cast::<u32>(),
                ..Default::default()
            },
            None,
        )
        .map_err(|e| format!("create_shader_module failed: {e:?}"))
}

unsafe fn create_image(
    device: &ash::Device,
    extent: vk::Extent2D,
    format: vk::Format,
    layers: u32,
    usage: vk::ImageUsageFlags,
    external: bool,
) -> Result<vk::Image, String> {
    let external_info = vk::ExternalMemoryImageCreateInfo {
        handle_types: vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
        ..Default::default()
    };
    let info = vk::ImageCreateInfo {
        p_next: if external {
            &external_info as *const _ as *const c_void
        } else {
            ptr::null()
        },
        image_type: vk::ImageType::TYPE_2D,
        format,
        extent: vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        },
        mip_levels: 1,
        array_layers: layers,
        samples: vk::SampleCountFlags::TYPE_1,
        usage,
        ..Default::default()
    };
    device
        .create_image(&info, None)
        .map_err(|e| format!("create_image failed: {e:?}"))
}

unsafe fn create_image_view(
    device: &ash::Device,
    image: vk::Image,
    format: vk::Format,
    layers: u32,
) -> Result<vk::ImageView, String> {
    let info = vk::ImageViewCreateInfo {
        image,
        view_type: if layers == 1 {
            vk::ImageViewType::TYPE_2D
        } else {
            vk::ImageViewType::TYPE_2D_ARRAY
        },
        format,
        subresource_range: vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            level_count: 1,
            layer_count: layers,
            ..Default::default()
        },
        ..Default::default()
    };
    device
        .create_image_view(&info, None)
        .map_err(|e| format!("create_image_view failed: {e:?}"))
}

/// Upstream `vkhelper::allocateMemory` (`vkhelper.cpp:381-440`).
unsafe fn allocate_memory(
    instance: &ash::Instance,
    device: &ash::Device,
    physical_device: vk::PhysicalDevice,
    size: u64,
    types: u32,
    host_visible: bool,
    p_next: *const c_void,
) -> Result<vk::DeviceMemory, String> {
    let props = instance.get_physical_device_memory_properties(physical_device);
    let mut ideal = None;
    let mut fallback = None;
    for i in 0..props.memory_type_count as usize {
        if types & (1 << i) == 0 {
            continue;
        }
        let flags = props.memory_types[i].property_flags;
        let is_host_visible = flags.contains(
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        );
        if host_visible && !is_host_visible {
            continue;
        }
        let is_device_local = flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        if is_device_local && ideal.is_none() {
            ideal = Some(i as u32);
        }
        if !is_device_local && fallback.is_none() {
            fallback = Some(i as u32);
        }
    }

    let info = vk::MemoryAllocateInfo {
        p_next,
        allocation_size: size,
        ..Default::default()
    };
    if let Some(idx) = ideal {
        let info = vk::MemoryAllocateInfo {
            memory_type_index: idx,
            ..info
        };
        if let Ok(mem) = device.allocate_memory(&info, None) {
            return Ok(mem);
        }
    }
    let idx = fallback.ok_or_else(|| "No suitable memory type found for allocation".to_owned())?;
    let info = vk::MemoryAllocateInfo {
        memory_type_index: idx,
        ..info
    };
    device
        .allocate_memory(&info, None)
        .map_err(|e| format!("allocate_memory failed: {e:?}"))
}

/// Upstream `vkhelper::createDescriptorSet` (`vkhelper.cpp:444-478`).
unsafe fn descriptor_pool(
    device: &ash::Device,
    sampled_images: u32,
    storage_images: u32,
) -> Result<vk::DescriptorPool, String> {
    let sizes = [
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::SAMPLER,
            descriptor_count: 3,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::SAMPLED_IMAGE,
            descriptor_count: sampled_images,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_IMAGE,
            descriptor_count: storage_images,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_BUFFER,
            descriptor_count: 1,
        },
    ];
    device
        .create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo {
                flags: vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND,
                max_sets: 1,
                pool_size_count: sizes.len() as u32,
                p_pool_sizes: sizes.as_ptr(),
                ..Default::default()
            },
            None,
        )
        .map_err(|e| format!("create_descriptor_pool failed: {e:?}"))
}

/// Upstream `vkhelper::createBuffer` (`vkhelper.cpp:331-377`) for `UniformBuffer`.
unsafe fn create_uniform_buffer(
    instance: &ash::Instance,
    device: &ash::Device,
    physical_device: vk::PhysicalDevice,
    initial: &UniformBuffer,
) -> Result<(vk::Buffer, vk::DeviceMemory, *mut UniformBuffer), String> {
    let buffer = device
        .create_buffer(
            &vk::BufferCreateInfo {
                size: size_of::<UniformBuffer>() as u64,
                usage: vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                ..Default::default()
            },
            None,
        )
        .map_err(|e| format!("create_buffer failed: {e:?}"))?;
    let result = (|| -> Result<(vk::DeviceMemory, *mut UniformBuffer), String> {
        let requirements = device.get_buffer_memory_requirements(buffer);
        let memory = allocate_memory(
            instance,
            device,
            physical_device,
            requirements.size,
            requirements.memory_type_bits,
            true,
            ptr::null(),
        )?;
        device
            .bind_buffer_memory(buffer, memory, 0)
            .map_err(|e| format!("bind_buffer_memory (uniform) failed: {e:?}"))?;
        let mapped = device
            .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            .map_err(|e| format!("map_memory failed: {e:?}"))?
            .cast::<UniformBuffer>();
        ptr::write_unaligned(mapped, *initial);
        Ok((memory, mapped))
    })();
    match result {
        Ok((memory, mapped)) => Ok((buffer, memory, mapped)),
        Err(e) => {
            device.destroy_buffer(buffer, None);
            Err(e)
        }
    }
}

/// Upstream `vkhelper::createSampler` (`vkhelper.cpp:309-329`).
unsafe fn create_sampler(
    device: &ash::Device,
    mode: vk::SamplerAddressMode,
    compare: vk::CompareOp,
    white: bool,
) -> Result<vk::Sampler, String> {
    device
        .create_sampler(
            &vk::SamplerCreateInfo {
                mag_filter: vk::Filter::LINEAR,
                min_filter: vk::Filter::LINEAR,
                mipmap_mode: vk::SamplerMipmapMode::LINEAR,
                address_mode_u: mode,
                address_mode_v: mode,
                address_mode_w: mode,
                compare_op: compare,
                max_lod: vk::LOD_CLAMP_NONE,
                border_color: if white {
                    vk::BorderColor::FLOAT_OPAQUE_WHITE
                } else {
                    vk::BorderColor::FLOAT_TRANSPARENT_BLACK
                },
                ..Default::default()
            },
            None,
        )
        .map_err(|e| format!("create_sampler failed: {e:?}"))
}

unsafe fn allocate_command_buffer(
    device: &ash::Device,
    pool: vk::CommandPool,
) -> Result<vk::CommandBuffer, String> {
    device
        .allocate_command_buffers(
            &vk::CommandBufferAllocateInfo {
                command_pool: pool,
                command_buffer_count: 1,
                ..Default::default()
            },
        )
        .map_err(|e| format!("allocate_command_buffers failed: {e:?}"))?
        .first()
        .copied()
        .ok_or_else(|| "allocate_command_buffers returned no buffer".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_buffer_layout_matches_upstream() {
        assert_eq!(size_of::<UniformBuffer>(), 24);
        assert_eq!(std::mem::offset_of!(UniformBuffer, timestamp), 0);
        assert_eq!(std::mem::offset_of!(UniformBuffer, iteration), 4);
        assert_eq!(std::mem::offset_of!(UniformBuffer, transfer_function), 8);
        assert_eq!(std::mem::offset_of!(UniformBuffer, color_space), 12);
        assert_eq!(std::mem::offset_of!(UniformBuffer, resolution_inv_scale), 16);
        assert_eq!(std::mem::offset_of!(UniformBuffer, ui_threshold), 20);
        assert_eq!(size_of::<PushConstants>(), 12);
        assert_eq!(std::mem::offset_of!(PushConstants, special_flag), 0);
        assert_eq!(std::mem::offset_of!(PushConstants, subiteration), 4);
        assert_eq!(std::mem::offset_of!(PushConstants, special_flag2), 8);
    }

    #[test]
    fn enum_values_match_upstream() {
        assert_eq!(ColorSpace::Srgb as u32, 0);
        assert_eq!(ColorSpace::Hdr10 as u32, 1);
        assert_eq!(ColorSpace::Scrgb as u32, 2);
        assert_eq!(ColorSpace::DciP3 as u32, 3);
        assert_eq!(TransferFunction::Srgb as u32, 0);
        assert_eq!(TransferFunction::Linear as u32, 1);
        assert_eq!(TransferFunction::Hdr10Pq as u32, 2);
        assert_eq!(TransferFunction::Hdr10Hlg as u32, 3);
        assert_eq!(TransferFunction::ScrgbNl as u32, 4);
        assert_eq!(TransferFunction::DciP3 as u32, 5);
    }

    #[test]
    fn shader_library_lookup_and_hbd_name_match_upstream() {
        assert_eq!(shader_resource_name("lsfg4.0-gamma0.fwd", false, 1), "lsfg4.0-gamma0.fwd");
        assert_eq!(shader_resource_name("lsfg4.0-gamma0.fwd", true, 1), "lsfg4.0-gamma0.fwd1");
        assert_eq!(shader_resource_name("lsfg4.0-gamma0.fwd", true, 2), "lsfg4.0-gamma0.fwd2");

        let mut lib = V4ShaderLibrary::new();
        lib.insert_base("lsfg4.0-prepare", vec![1, 2, 3, 4]);
        lib.insert_quality("lsfg4.0-alpha0", vec![5, 6, 7, 8]);
        lib.insert_performance("lsfg4.0-alpha0", vec![9, 10, 11, 12]);
        assert_eq!(lib.shader("lsfg4.0-prepare", false), Some(&[1, 2, 3, 4][..]));
        assert_eq!(lib.shader("lsfg4.0-prepare", true), Some(&[1, 2, 3, 4][..]));
        assert_eq!(lib.shader("lsfg4.0-alpha0", false), Some(&[5, 6, 7, 8][..]));
        assert_eq!(lib.shader("lsfg4.0-alpha0", true), Some(&[9, 10, 11, 12][..]));
        assert_eq!(lib.shader("missing", false), None);

        let extracted = HashMap::from([
            ("lsfg4.0-prepare".to_owned(), vec![1, 2, 3, 4]),
            ("half/lsfg4.0-prepare".to_owned(), vec![5, 6, 7, 8]),
        ]);
        let fp32 = V4ShaderLibrary::from_extracted(extracted.clone(), false);
        let fp16 = V4ShaderLibrary::from_extracted(extracted, true);
        assert_eq!(fp32.shader("lsfg4.0-prepare", false), Some(&[1, 2, 3, 4][..]));
        assert_eq!(fp16.shader("lsfg4.0-prepare", false), Some(&[5, 6, 7, 8][..]));
    }
}
