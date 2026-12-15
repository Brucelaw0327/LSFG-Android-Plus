//! Pure helpers ported from framegen/src/common/utils.cpp and
//! framegen/src/common/exception.cpp.

use ash::vk;

/// Convert a sync2 stage mask to a sync1 stage mask used by the legacy
/// vkCmdPipelineBarrier path on devices without synchronization2.
pub fn sync2_to_sync1_stages(mask: u64) -> u32 {
    use vk::PipelineStageFlags as F1;
    use vk::PipelineStageFlags2 as F2;

    let mut out = (mask & 0xFFFF_FFFF) as u32;
    let sync2_new_bits = (F2::COPY
        | F2::RESOLVE
        | F2::BLIT
        | F2::CLEAR
        | F2::INDEX_INPUT
        | F2::VERTEX_ATTRIBUTE_INPUT
        | F2::PRE_RASTERIZATION_SHADERS)
        .as_raw();
    if mask & sync2_new_bits != 0 {
        out |= F1::TRANSFER.as_raw();
    }
    if out == 0 && mask != 0 {
        out = F1::ALL_COMMANDS.as_raw();
    }
    out
}

/// Convert a sync2 access mask to a sync1 access mask (same low-32-bit rule as
/// stages; sync2-only bits are folded onto SHADER_READ / SHADER_WRITE).
pub fn sync2_to_sync1_access(mask: u64) -> u32 {
    use vk::AccessFlags as A1;
    use vk::AccessFlags2 as A2;

    let mut out = (mask & 0xFFFF_FFFF) as u32;
    let sync2_new_bits = (A2::SHADER_SAMPLED_READ | A2::SHADER_STORAGE_READ).as_raw();
    if mask & sync2_new_bits != 0 {
        out |= A1::SHADER_READ.as_raw();
    }
    if mask & A2::SHADER_STORAGE_WRITE.as_raw() != 0 {
        out |= A1::SHADER_WRITE.as_raw();
    }
    out
}

/// Compat shim for vkCmdPipelineBarrier2. On Vulkan 1.3 devices the core
/// entry point is used; on older devices the dependency info is translated
/// to the legacy sync1 vkCmdPipelineBarrier call (same rules as the C++ shim).
pub fn cmd_pipeline_barrier2(command_buffer: &crate::core::CommandBuffer, dep: &vk::DependencyInfo<'_>) {
    let core = command_buffer.core_arc();
    let dev = core.ash_device();
    let cb = command_buffer.handle();

    if core.api13 {
        unsafe { dev.cmd_pipeline_barrier2(cb, dep) };
        return;
    }

    let mut src_stage: u32 = 0;
    let mut dst_stage: u32 = 0;

    let mut mem_barriers = Vec::with_capacity(dep.memory_barrier_count as usize);
    if !dep.p_memory_barriers.is_null() {
        for i in 0..dep.memory_barrier_count as usize {
            let m2 = unsafe { &*dep.p_memory_barriers.add(i) };
            src_stage |= sync2_to_sync1_stages(m2.src_stage_mask.as_raw());
            dst_stage |= sync2_to_sync1_stages(m2.dst_stage_mask.as_raw());
            mem_barriers.push(vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::from_raw(
                    sync2_to_sync1_access(m2.src_access_mask.as_raw()),
                ),
                dst_access_mask: vk::AccessFlags::from_raw(
                    sync2_to_sync1_access(m2.dst_access_mask.as_raw()),
                ),
                ..Default::default()
            });
        }
    }

    let mut buf_barriers = Vec::with_capacity(dep.buffer_memory_barrier_count as usize);
    if !dep.p_buffer_memory_barriers.is_null() {
        for i in 0..dep.buffer_memory_barrier_count as usize {
            let b2 = unsafe { &*dep.p_buffer_memory_barriers.add(i) };
            src_stage |= sync2_to_sync1_stages(b2.src_stage_mask.as_raw());
            dst_stage |= sync2_to_sync1_stages(b2.dst_stage_mask.as_raw());
            buf_barriers.push(vk::BufferMemoryBarrier {
                src_access_mask: vk::AccessFlags::from_raw(
                    sync2_to_sync1_access(b2.src_access_mask.as_raw()),
                ),
                dst_access_mask: vk::AccessFlags::from_raw(
                    sync2_to_sync1_access(b2.dst_access_mask.as_raw()),
                ),
                src_queue_family_index: b2.src_queue_family_index,
                dst_queue_family_index: b2.dst_queue_family_index,
                buffer: b2.buffer,
                offset: b2.offset,
                size: b2.size,
                ..Default::default()
            });
        }
    }

    let mut img_barriers = Vec::with_capacity(dep.image_memory_barrier_count as usize);
    if !dep.p_image_memory_barriers.is_null() {
        for i in 0..dep.image_memory_barrier_count as usize {
            let i2 = unsafe { &*dep.p_image_memory_barriers.add(i) };
            src_stage |= sync2_to_sync1_stages(i2.src_stage_mask.as_raw());
            dst_stage |= sync2_to_sync1_stages(i2.dst_stage_mask.as_raw());
            img_barriers.push(vk::ImageMemoryBarrier {
                src_access_mask: vk::AccessFlags::from_raw(
                    sync2_to_sync1_access(i2.src_access_mask.as_raw()),
                ),
                dst_access_mask: vk::AccessFlags::from_raw(
                    sync2_to_sync1_access(i2.dst_access_mask.as_raw()),
                ),
                old_layout: i2.old_layout,
                new_layout: i2.new_layout,
                src_queue_family_index: i2.src_queue_family_index,
                dst_queue_family_index: i2.dst_queue_family_index,
                image: i2.image,
                subresource_range: i2.subresource_range,
                ..Default::default()
            });
        }
    }

    if src_stage == 0 {
        src_stage = vk::PipelineStageFlags::ALL_COMMANDS.as_raw();
    }
    if dst_stage == 0 {
        dst_stage = vk::PipelineStageFlags::ALL_COMMANDS.as_raw();
    }
    unsafe {
        dev.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::from_raw(src_stage),
            vk::PipelineStageFlags::from_raw(dst_stage),
            vk::DependencyFlags::empty(),
            &mem_barriers,
            &buf_barriers,
            &img_barriers,
        );
    }
}

/// Builder for image memory barriers, mirroring LSFG::Utils::BarrierBuilder.
pub struct BarrierBuilder<'a> {
    command_buffer: &'a crate::core::CommandBuffer,
    barriers: Vec<vk::ImageMemoryBarrier2<'static>>,
}

impl<'a> BarrierBuilder<'a> {
    pub fn new(buffer: &'a crate::core::CommandBuffer) -> Self {
        Self {
            command_buffer: buffer,
            barriers: Vec::with_capacity(16),
        }
    }

    pub fn add_r2w(&mut self, image: &crate::core::Image) -> &mut Self {
        self.barriers.push(vk::ImageMemoryBarrier2 {
            src_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
            src_access_mask: vk::AccessFlags2::SHADER_READ,
            dst_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
            dst_access_mask: vk::AccessFlags2::SHADER_WRITE,
            old_layout: image.get_layout(),
            new_layout: vk::ImageLayout::GENERAL,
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
        image.set_layout(vk::ImageLayout::GENERAL);
        self
    }

    pub fn add_w2r(&mut self, image: &crate::core::Image) -> &mut Self {
        self.barriers.push(vk::ImageMemoryBarrier2 {
            src_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
            src_access_mask: vk::AccessFlags2::SHADER_WRITE,
            dst_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
            dst_access_mask: vk::AccessFlags2::SHADER_READ,
            old_layout: image.get_layout(),
            new_layout: vk::ImageLayout::GENERAL,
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
        image.set_layout(vk::ImageLayout::GENERAL);
        self
    }

    pub fn add_optional_r2w(&mut self, image: Option<&crate::core::Image>) -> &mut Self {
        if let Some(img) = image {
            self.add_r2w(img);
        }
        self
    }

    pub fn add_optional_w2r(&mut self, image: Option<&crate::core::Image>) -> &mut Self {
        if let Some(img) = image {
            self.add_w2r(img);
        }
        self
    }

    pub fn add_r2w_many(&mut self, images: &[crate::core::Image]) -> &mut Self {
        for img in images {
            self.add_r2w(img);
        }
        self
    }

    pub fn add_w2r_many(&mut self, images: &[crate::core::Image]) -> &mut Self {
        for img in images {
            self.add_w2r(img);
        }
        self
    }

    pub fn build(&self) {
        if self.barriers.is_empty() {
            return;
        }
        let dep = vk::DependencyInfo {
            image_memory_barrier_count: self.barriers.len() as u32,
            p_image_memory_barriers: self.barriers.as_ptr(),
            ..Default::default()
        };
        cmd_pipeline_barrier2(self.command_buffer, &dep);
    }
}