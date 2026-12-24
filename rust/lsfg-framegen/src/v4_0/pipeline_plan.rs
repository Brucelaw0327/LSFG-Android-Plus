//! Pure planning logic for the signature-driven LSFG 4.0 Vulkan pipeline.
//!
//! Ported from upstream `lsfg-vk-pipeline/src/pipeline.cpp` without any Vulkan
//! handles, so every formula can be unit tested on the host.

use std::collections::HashMap;

use ash::vk;

use super::signature::{BindingType, ExtentOp, ImageFlag, PassFlag, PassFlags, PipelineSignature};

/// Binding 0 is the uniform buffer (mirrors `pipeline.cpp:86-91`).
pub const UNIFORM_BINDING: u32 = 0;
/// Bindings 1..=3 are the three samplers (mirrors `pipeline.cpp:93-100`).
pub const SAMPLER_BINDINGS: [u32; 3] = [1, 2, 3];
/// Signature descriptors start at binding 4 (mirrors `pipeline.cpp:102`).
pub const FIRST_IMAGE_BINDING: u32 = 4;

/// Upstream `vkhelper::align`: `(size + align - 1) & ~(align - 1)`.
#[must_use]
pub fn align_up(size: u64, alignment: u64) -> u64 {
    debug_assert!(alignment.is_power_of_two() && alignment > 0);
    (size + alignment - 1) & !(alignment - 1)
}

/// Upstream `pipeline.cpp:34-49` `apply()` helper.
#[must_use]
pub fn apply(base: vk::Extent2D, flow: vk::Extent2D, op: &ExtentOp, double_width: bool) -> vk::Extent2D {
    let mut result = if op.flow { flow } else { base };
    for &(add, shift) in &op.operations {
        result.width = (result.width + add) >> shift;
        result.height = (result.height + add) >> shift;
    }
    if double_width {
        result.width = (result.width + 1) >> 1;
    }
    result
}

/// Upstream `pipeline.cpp:144-147` flow-scaled extent.
#[must_use]
pub fn flow_extent(extent: vk::Extent2D, flow: f32) -> vk::Extent2D {
    vk::Extent2D {
        width: (extent.width as f32 * flow) as u32,
        height: (extent.height as f32 * flow) as u32,
    }
}

/// Descriptor type of a planned layout binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptorKind {
    UniformBuffer,
    Sampler,
    SampledImage,
    StorageImage,
}

/// One entry of `VkDescriptorSetLayoutCreateInfo::pBindings`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorBindingPlan {
    pub binding: u32,
    pub ty: DescriptorKind,
    pub descriptor_count: u32,
}

/// Result of `pipeline.cpp:79-123`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DescriptorLayoutPlan {
    pub bindings: Vec<DescriptorBindingPlan>,
    pub sampled_image_count: u32,
    pub storage_image_count: u32,
}

/// Build the descriptor set layout binding list and pool counts.
#[must_use]
pub fn build_descriptor_layout_plan(signature: &PipelineSignature) -> DescriptorLayoutPlan {
    let mut bindings = Vec::with_capacity(4 + signature.descriptors.len());
    bindings.push(DescriptorBindingPlan {
        binding: UNIFORM_BINDING,
        ty: DescriptorKind::UniformBuffer,
        descriptor_count: 1,
    });
    for (i, &binding) in SAMPLER_BINDINGS.iter().enumerate() {
        bindings.push(DescriptorBindingPlan {
            binding,
            ty: DescriptorKind::Sampler,
            descriptor_count: 1,
        });
        debug_assert_eq!(binding, i as u32 + 1);
    }

    let mut sampled_image_count = 0u32;
    let mut storage_image_count = 0u32;
    let mut binding_idx = FIRST_IMAGE_BINDING;
    for desc in &signature.descriptors {
        let mut descriptor_count = desc.resources.len() as u32;
        if descriptor_count == 1 {
            let image = &signature.images[desc.resources[0]];
            if image.flags.contains(ImageFlag::Mipmaps) {
                descriptor_count = image.count;
            }
        }
        let ty = match desc.ty {
            BindingType::StorageImage => DescriptorKind::StorageImage,
            BindingType::SampledImage => DescriptorKind::SampledImage,
        };
        bindings.push(DescriptorBindingPlan {
            binding: binding_idx,
            ty,
            descriptor_count,
        });
        binding_idx += 1;
        match ty {
            DescriptorKind::StorageImage => storage_image_count += descriptor_count,
            DescriptorKind::SampledImage => sampled_image_count += descriptor_count,
            _ => unreachable!(),
        }
    }

    DescriptorLayoutPlan {
        bindings,
        sampled_image_count,
        storage_image_count,
    }
}

/// One `VkImage` created for an `ImageSignature` (mirrors `pipeline.cpp:166-254`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubImagePlan {
    pub extent: vk::Extent2D,
    /// `arrayLayers` of the `VkImage`.
    pub layers: u32,
    /// `ExternalInput` or `ExternalOutput` image with a dedicated exportable allocation.
    pub external: bool,
    /// `ExternalInput` uses `TRANSFER_DST`, `ExternalOutput` uses `TRANSFER_SRC`.
    pub transfer_dst: bool,
}

/// Planned `VkImage` list for one signature image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImagePlan {
    pub format: vk::Format,
    pub subimages: Vec<SubImagePlan>,
}

/// Select the format and subimage extents/layers for every signature image.
///
/// Mirrors `pipeline.cpp:155-254`: `hbdFormat[hbd - 1]` for `HbdVariant` images,
/// `apply(extent, flowExtent, extentOp, false)`, `(1 << i) - 1` ceiling bias
/// for `Ceiled`, one subimage per mip level for `Mipmaps`, and a single
/// external subimage for `ExternalInput` / `ExternalOutput`.
#[must_use]
pub fn plan_images(
    signature: &PipelineSignature,
    extent: vk::Extent2D,
    flow: f32,
    hbd: u8,
) -> Vec<ImagePlan> {
    let flow_ext = flow_extent(extent, flow);
    let mut out = Vec::with_capacity(signature.images.len());

    for image_sig in &signature.images {
        let has_hbd_variant = image_sig.flags.contains(ImageFlag::HbdVariant);
        let format = if has_hbd_variant && hbd > 0 {
            image_sig.hbd_format[(hbd - 1) as usize]
        } else {
            image_sig.format
        };
        let format = vk::Format::from_raw(format as i32);
        let base_extent = apply(extent, flow_ext, &image_sig.extent_op, false);
        let is_mipmapped = image_sig.flags.contains(ImageFlag::Mipmaps);
        let is_ceiled = image_sig.flags.contains(ImageFlag::Ceiled);
        let is_external = image_sig
            .flags
            .intersects(ImageFlag::ExternalInput | ImageFlag::ExternalOutput);
        let is_input = image_sig.flags.contains(ImageFlag::ExternalInput);

        let mut subimages = Vec::new();
        for i in 0..image_sig.count {
            let bias = 1u32.checked_shl(i).map_or(u32::MAX, |v| v - 1);
            let ceiled = if is_ceiled { bias } else { 0 };
            let image_extent = vk::Extent2D {
                width: ((base_extent.width + ceiled) >> i).max(1),
                height: ((base_extent.height + ceiled) >> i).max(1),
            };

            if is_external {
                subimages.push(SubImagePlan {
                    extent: image_extent,
                    layers: image_sig.count,
                    external: true,
                    transfer_dst: is_input,
                });
                break; // There can only be one image
            }

            subimages.push(SubImagePlan {
                extent: image_extent,
                layers: if is_mipmapped { 1 } else { image_sig.count },
                external: false,
                transfer_dst: false,
            });
            if !is_mipmapped {
                break;
            }
        }

        out.push(ImagePlan { format, subimages });
    }

    out
}

/// Sub-segment of one `Image` inside a `MemorySegment` (`pipeline.cpp:304-313`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemorySubSegment {
    pub size: u64,
    pub offset: u64,
}

/// One image's contiguous range inside an allocation (`pipeline.cpp:158-163`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemorySegment {
    pub image_idx: usize,
    pub subsegments: Vec<MemorySubSegment>,
    pub size: u64,
    pub offset: u64,
}

/// One `VkDeviceMemory` allocation and its packed segments (`pipeline.cpp:166-171`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AllocationPlan {
    pub segments: Vec<MemorySegment>,
    pub size: u64,
}

/// Pack image subimages into two allocations using upstream's greedy fit.
///
/// `subimage_aligned_sizes[i][j]` is `align_up(subimage.memory.size, alignment)`
/// for non-external images; external images are ignored (dedicated allocations).
/// Mirrors `pipeline.cpp:273-362`: images are visited in descending total size,
/// `Pinned` images go to allocation 1 at monotonically increasing offsets, and
/// non-pinned images go to allocation 0 at the first offset that does not
/// overlap any placement with an intersecting lifetime.
#[must_use]
pub fn plan_allocations(
    signature: &PipelineSignature,
    subimage_aligned_sizes: &[Vec<u64>],
    _alignment: u64,
) -> [AllocationPlan; 2] {
    let mut image_sizes = vec![0u64; signature.images.len()];
    for (i, sizes) in subimage_aligned_sizes.iter().enumerate() {
        image_sizes[i] = sizes.iter().sum();
    }

    let mut order: Vec<usize> = (0..signature.images.len()).collect();
    order.sort_by(|&a, &b| image_sizes[b].cmp(&image_sizes[a]));

    let mut allocations = [AllocationPlan::default(), AllocationPlan::default()];
    let mut placements: Vec<usize> = Vec::new();

    for image_idx in order {
        let flags = signature.images[image_idx].flags;
        if flags.intersects(ImageFlag::ExternalInput | ImageFlag::ExternalOutput) {
            continue; // External inputs have dedicated allocations
        }

        let alloc_idx = if flags.contains(ImageFlag::Pinned) { 1 } else { 0 };
        let allocation = &mut allocations[alloc_idx];
        let mut segment = MemorySegment {
            image_idx,
            subsegments: Vec::with_capacity(subimage_aligned_sizes[image_idx].len()),
            ..Default::default()
        };
        let mut size = 0u64;
        for &aligned_size in &subimage_aligned_sizes[image_idx] {
            segment.subsegments.push(MemorySubSegment {
                size: aligned_size,
                offset: size,
            });
            size += aligned_size;
        }
        segment.size = size;

        if flags.contains(ImageFlag::Pinned) {
            segment.offset = allocation.size;
            allocation.size += size;
        } else {
            let lifetime = signature.images[image_idx].lifetime;
            let mut offset = 0u64;
            for &other_segment_idx in &placements {
                let other_segment = &allocation.segments[other_segment_idx];
                if other_segment.image_idx == image_idx {
                    continue; // Skip self
                }
                let other_lifetime = signature.images[other_segment.image_idx].lifetime;
                if lifetime.0 > other_lifetime.1 || lifetime.1 < other_lifetime.0 {
                    continue; // Skip horizontally non-overlapping
                }
                if offset >= other_segment.offset + other_segment.size
                    || other_segment.offset >= offset + size
                {
                    continue; // Skip vertically non-overlapping
                }
                offset = other_segment.offset + other_segment.size;
            }

            allocation.size = allocation.size.max(offset + size);
            segment.offset = offset;

            let new_idx = allocation.segments.len();
            let insert_at = placements.partition_point(|&a| {
                allocation.segments[a].offset <= segment.offset
            });
            placements.insert(insert_at, new_idx);
        }

        allocation.segments.push(segment);
    }

    allocations
}

/// One dispatch iteration of a sub-stage (`pipeline.hpp:188-193`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubIterationPlan {
    pub iteration_index: u32,
    pub dispatch: vk::Extent2D,
    pub flags: PassFlags,
    pub skip: bool,
}

/// Consecutive dispatches of one shader (`pipeline.hpp:196-199`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubStagePlan {
    pub shader: &'static str,
    pub subiterations: Vec<SubIterationPlan>,
}

/// One execution stage (`pipeline.hpp:202-206`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagePlan {
    pub substages: Vec<SubStagePlan>,
    pub sampled_images: Vec<usize>,
    pub storage_images: Vec<usize>,
}

/// Expand `signature.stages` into sub-stages/sub-iterations and apply
/// `SkipLeading` / `SkipTrailing` / `Special` rules.
///
/// Mirrors `pipeline.cpp:592-641`. `indices` is global across all stages, keyed
/// by shader name, exactly as upstream's `std::unordered_map`.
#[must_use]
pub fn build_stage_plan(
    signature: &PipelineSignature,
    extent: vk::Extent2D,
    flow: f32,
    iters: u32,
) -> Vec<StagePlan> {
    let flow_ext = flow_extent(extent, flow);
    let mut indices: HashMap<&'static str, u32> = HashMap::new();
    let mut stages = Vec::with_capacity(signature.stages.len());

    for stage_sig in &signature.stages {
        let mut stage = StagePlan {
            substages: vec![SubStagePlan {
                shader: "",
                subiterations: Vec::new(),
            }],
            sampled_images: Vec::new(),
            storage_images: Vec::new(),
        };

        for &pass_idx in &stage_sig.passes {
            let pass = &signature.passes[pass_idx];
            // Upstream skips only `std::nullopt` (`!resource.idx()`); index 0
            // is a valid image (the external input of v4.0).
            for resource in &pass.inputs {
                if let Some(idx) = resource.idx {
                    stage.sampled_images.push(idx);
                }
            }
            for resource in &pass.outputs {
                if let Some(idx) = resource.idx {
                    stage.storage_images.push(idx);
                }
            }

            if !stage.substages.last().unwrap().shader.is_empty()
                && stage.substages.last().unwrap().shader != pass.shader
            {
                stage.substages.push(SubStagePlan {
                    shader: "",
                    subiterations: Vec::new(),
                });
            }

            let substage = stage.substages.last_mut().unwrap();
            substage.shader = pass.shader;
            let iteration_index = {
                let counter = indices.entry(pass.shader).or_insert(0);
                let i = *counter;
                *counter += 1;
                i
            };
            substage.subiterations.push(SubIterationPlan {
                iteration_index,
                dispatch: apply(
                    extent,
                    flow_ext,
                    &pass.dispatch_op,
                    pass.flags.contains(PassFlag::TwiceAsWide),
                ),
                flags: pass.flags,
                skip: false,
            });
        }

        stages.push(stage);
    }

    for stage in &mut stages {
        for substage in &mut stage.substages {
            let total = indices.get(substage.shader).copied().unwrap_or(0);
            for si in &mut substage.subiterations {
                if si.flags.contains(PassFlag::SkipTrailing) {
                    si.skip = si.iteration_index >= iters;
                } else if si.flags.contains(PassFlag::SkipLeading) {
                    si.skip = si.iteration_index < total.saturating_sub(iters);
                    if si.iteration_index == total.saturating_sub(iters) {
                        si.flags |= PassFlag::Special;
                    }
                }
            }
        }
    }

    stages
}

/// Upstream `pipeline.cpp:871-872` persistence and cache key for transfer cmdbufs.
#[must_use]
pub fn trans_cmdbuf_key(index: u32, total: u32) -> (bool, u64) {
    let persist = total > 8;
    let key = if persist {
        (u64::from(index) << 32) | u64::from(total)
    } else {
        u64::from(index)
    };
    (persist, key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v4_0::signature::{
        BindingSignature, ExtentOp, Format, ImageSignature, PassSignature,
        Resource, StageSignature,
    };
    use crate::v4_0::v4_0_pipeline::get_pipeline_signature;

    fn ext(w: u32, h: u32) -> vk::Extent2D {
        vk::Extent2D { width: w, height: h }
    }

    #[test]
    fn apply_matches_upstream_formula() {
        let base = ext(1920, 1080);
        let flow = ext(960, 540);

        // No operations, base extent.
        assert_eq!(apply(base, flow, &ExtentOp::new(false), false), base);
        // Flow base with a single (add, shift) pair: (960 + 63) >> 6 = 15.
        assert_eq!(
            apply(base, flow, &ExtentOp::from_flow(63, 6), false),
            ext(15, 9)
        );
        // Multiple operations in sequence: ((1920 + 7) >> 3) = 240, then (240 + 1) >> 1 = 120.
        let mut op = ExtentOp::new(false);
        op += ExtentOp::op(false, 7, 3);
        op += ExtentOp::op(false, 1, 1);
        assert_eq!(apply(base, flow, &op, false), ext(120, 68));
        // TwiceAsWide: width = (width + 1) >> 1, height unchanged.
        assert_eq!(apply(base, flow, &ExtentOp::new(false), true), ext(960, 1080));
        assert_eq!(apply(base, flow, &ExtentOp::from_flow(1, 1), true), ext(240, 270));
    }

    #[test]
    fn flow_extent_matches_upstream_truncation() {
        assert_eq!(flow_extent(ext(1920, 1080), 0.75), ext(1440, 810));
        assert_eq!(flow_extent(ext(1921, 1081), 0.5), ext(960, 540));
    }

    #[test]
    fn descriptor_layout_bindings_follow_upstream_order_and_counts() {
        let sig = get_pipeline_signature();
        let plan = build_descriptor_layout_plan(sig);
        assert_eq!(plan.bindings.len(), 4 + sig.descriptors.len());
        assert_eq!(plan.bindings[0], DescriptorBindingPlan {
            binding: 0,
            ty: DescriptorKind::UniformBuffer,
            descriptor_count: 1,
        });
        for (i, binding) in SAMPLER_BINDINGS.iter().enumerate() {
            assert_eq!(plan.bindings[1 + i], DescriptorBindingPlan {
                binding: *binding,
                ty: DescriptorKind::Sampler,
                descriptor_count: 1,
            });
        }
        let mut expected_sampled = 0u32;
        let mut expected_storage = 0u32;
        for (i, desc) in sig.descriptors.iter().enumerate() {
            let mut count = desc.resources.len() as u32;
            if count == 1 && sig.images[desc.resources[0]].flags.contains(ImageFlag::Mipmaps) {
                count = sig.images[desc.resources[0]].count;
            }
            let expected_ty = match desc.ty {
                BindingType::StorageImage => DescriptorKind::StorageImage,
                BindingType::SampledImage => DescriptorKind::SampledImage,
            };
            assert_eq!(plan.bindings[4 + i], DescriptorBindingPlan {
                binding: (4 + i) as u32,
                ty: expected_ty,
                descriptor_count: count,
            });
            if expected_ty == DescriptorKind::StorageImage {
                expected_storage += count;
            } else {
                expected_sampled += count;
            }
        }
        assert_eq!(plan.sampled_image_count, expected_sampled);
        assert_eq!(plan.storage_image_count, expected_storage);
        // The concrete v4.0 signature has 367 images, 108 descriptors, and two
        // single-resource Mipmaps descriptors whose counts expand to 7 and 3.
        assert_eq!(plan.bindings.len(), 112);
        let mip_counts: Vec<u32> = sig.descriptors.iter().enumerate()
            .filter(|(_, d)| d.resources.len() == 1
                && sig.images[d.resources[0]].flags.contains(ImageFlag::Mipmaps))
            .map(|(i, d)| {
                assert_eq!(plan.bindings[4 + i].descriptor_count, sig.images[d.resources[0]].count);
                plan.bindings[4 + i].descriptor_count
            })
            .collect();
        assert_eq!(mip_counts, vec![7, 7, 3, 3]);
    }

    #[test]
    fn descriptor_layout_handles_multi_mipmaps_descriptor_count() {
        let mut sig = PipelineSignature::default();
        sig.images.push(ImageSignature {
            format: Format::RGBA8888,
            count: 5,
            flags: ImageFlag::Mipmaps.into(),
            ..Default::default()
        });
        sig.descriptors.push(BindingSignature {
            ty: BindingType::StorageImage,
            resources: vec![0],
        });
        let plan = build_descriptor_layout_plan(&sig);
        assert_eq!(plan.bindings.len(), 5);
        assert_eq!(plan.bindings[4].descriptor_count, 5);
        assert_eq!(plan.storage_image_count, 5);
        assert_eq!(plan.sampled_image_count, 0);
    }

    #[test]
    fn image_extent_and_mip_plan_match_upstream() {
        let mut sig = PipelineSignature::default();
        let external_in = sig.images.len();
        sig.images.push(ImageSignature {
            format: Format::RGBA8888,
            hbd_format: vec![Format::ABGR1010102, Format::RGBA16161616],
            flags: ImageFlag::Pinned | ImageFlag::ExternalInput | ImageFlag::HbdVariant,
            extent_op: ExtentOp::new(false),
            count: 2,
            ..Default::default()
        });
        let mipmaps = sig.images.len();
        sig.images.push(ImageSignature {
            format: Format::RGBA8888,
            flags: ImageFlag::Mipmaps | ImageFlag::Ceiled,
            extent_op: ExtentOp::from_flow(127, 7),
            count: 3,
            ..Default::default()
        });
        let layered = sig.images.len();
        sig.images.push(ImageSignature {
            format: Format::R8,
            flags: ImageFlag::Mipmaps.into(),
            extent_op: ExtentOp::new(true),
            count: 2,
            ..Default::default()
        });
        let plain = sig.images.len();
        sig.images.push(ImageSignature {
            format: Format::RG1616,
            extent_op: ExtentOp::new(false),
            count: 4,
            ..Default::default()
        });

        let base = ext(1920, 1080); // flow = 0.5 -> flowExtent = 960x540
        let plan = plan_images(&sig, base, 0.5, 2);

        // HBD variant 2 selects hbdFormat[1] and creates a single external image
        // with 2 layers and TRANSFER_DST usage.
        assert_eq!(plan[external_in].format, vk::Format::R16G16B16A16_SFLOAT);
        assert_eq!(plan[external_in].subimages.len(), 1);
        assert_eq!(plan[external_in].subimages[0], SubImagePlan {
            extent: base,
            layers: 2,
            external: true,
            transfer_dst: true,
        });
        assert_eq!(plan_images(&sig, base, 0.5, 0)[external_in].format, vk::Format::R8G8B8A8_UNORM);

        // Mipmaps|Ceiled: baseExtent = (960+127)>>7 = 8, (540+127)>>7 = 5;
        // i=0 bias=0 -> 8x5, i=1 bias=1 -> 4x2, i=2 bias=3 -> 2x1.
        assert_eq!(plan[mipmaps].subimages.len(), 3);
        assert_eq!(plan[mipmaps].subimages[0].extent, ext(8, 5));
        assert_eq!(plan[mipmaps].subimages[1].extent, ext(4, 3));
        assert_eq!(plan[mipmaps].subimages[2].extent, ext(2, 2));
        assert!(plan[mipmaps].subimages.iter().all(|s| s.layers == 1 && !s.external));

        // Mipmaps without Ceiled: baseExtent = 960x540, i=0 -> 960x540, i=1 -> 480x270.
        assert_eq!(plan[layered].subimages.len(), 2);
        assert_eq!(plan[layered].subimages[0].extent, ext(960, 540));
        assert_eq!(plan[layered].subimages[1].extent, ext(480, 270));

        // Non-mipmapped: one image with `count` layers.
        assert_eq!(plan[plain].subimages.len(), 1);
        assert_eq!(plan[plain].subimages[0].layers, 4);
    }

    #[test]
    fn substage_and_subiteration_expansion_matches_upstream() {
        // Two shaders: "a" used 4 times across 2 stages (aggregate), "b" used once.
        let mut sig = PipelineSignature::default();
        sig.passes.push(PassSignature {
            shader: "a",
            flags: PassFlag::SkipLeading.into(),
            inputs: vec![Resource::new(1)],
            outputs: vec![Resource::new(2)],
            dispatch_op: ExtentOp::from_flow(7, 3),
        });
        sig.passes.push(PassSignature {
            shader: "a",
            flags: PassFlag::SkipLeading | PassFlag::TwiceAsWide,
            inputs: vec![Resource::new(2)],
            outputs: vec![Resource::new(3)],
            dispatch_op: ExtentOp::new(false),
        });
        sig.passes.push(PassSignature {
            shader: "b",
            flags: PassFlag::Special | PassFlag::Special2,
            inputs: vec![Resource::new(3)],
            outputs: vec![Resource::new(4)],
            dispatch_op: ExtentOp::new(false),
        });
        sig.stages.push(StageSignature { passes: vec![0, 1, 2] });
        sig.stages.push(StageSignature { passes: vec![0] });

        // iters = 2, total(a) = 3 => total - iters = 1, so iteration 0 is skipped
        // and iteration 1 gets the Special flag.
        let stages = build_stage_plan(&sig, ext(100, 64), 1.0, 2);
        assert_eq!(stages.len(), 2);
        assert_eq!(stages[0].sampled_images, vec![1, 2, 3]);
        assert_eq!(stages[0].storage_images, vec![2, 3, 4]);
        // Passes are grouped by consecutive shader name: a, a, b.
        assert_eq!(stages[0].substages.len(), 2);
        assert_eq!(stages[0].substages[0].shader, "a");
        assert_eq!(stages[0].substages[0].subiterations.len(), 2);
        assert_eq!(stages[0].substages[0].subiterations[0].iteration_index, 0);
        assert!(stages[0].substages[0].subiterations[0].skip);
        assert_eq!(stages[0].substages[0].subiterations[0].dispatch, ext(13, 8));
        assert_eq!(stages[0].substages[0].subiterations[1].iteration_index, 1);
        assert!(!stages[0].substages[0].subiterations[1].skip);
        assert!(stages[0].substages[0].subiterations[1].flags.contains(PassFlag::Special));
        assert_eq!(stages[0].substages[0].subiterations[1].dispatch, ext(50, 64));

        assert_eq!(stages[0].substages[1].shader, "b");
        assert_eq!(stages[0].substages[1].subiterations[0].iteration_index, 0);
        assert!(!stages[0].substages[1].subiterations[0].skip);
        assert!(stages[0].substages[1].subiterations[0].flags.contains(PassFlag::Special2));

        // Stage 1 reuses shader "a" and continues the global iteration counter (index 2).
        assert_eq!(stages[1].substages.len(), 1);
        assert_eq!(stages[1].substages[0].subiterations[0].iteration_index, 2);
        assert!(!stages[1].substages[0].subiterations[0].skip);
        assert_eq!(stages[1].substages[0].subiterations[0].dispatch, ext(13, 8));
    }

    #[test]
    fn resource_index_zero_is_included_and_nullopt_skipped() {
        let mut sig = PipelineSignature::default();
        sig.passes.push(PassSignature {
            shader: "a",
            inputs: vec![Resource::invalid(), Resource::new(0)],
            outputs: vec![Resource::invalid(), Resource::new(0)],
            ..Default::default()
        });
        sig.stages.push(StageSignature { passes: vec![0] });
        let stages = build_stage_plan(&sig, ext(64, 64), 1.0, 1);
        assert_eq!(stages[0].sampled_images, vec![0]);
        assert_eq!(stages[0].storage_images, vec![0]);
    }

    #[test]
    fn skip_trailing_marks_late_iterations() {
        let mut sig = PipelineSignature::default();
        sig.passes.push(PassSignature {
            shader: "a",
            flags: PassFlag::SkipTrailing.into(),
            ..Default::default()
        });
        sig.stages.push(StageSignature { passes: vec![0, 0, 0, 0] });
        let stages = build_stage_plan(&sig, ext(64, 64), 1.0, 2);
        let si = &stages[0].substages[0].subiterations;
        assert_eq!(si.iter().map(|s| s.skip).collect::<Vec<_>>(), vec![false, false, true, true]);
    }

    #[test]
    fn allocation_packing_follows_upstream_lifetime_fit() {
        // Image 0: non-pinned, lifetime (0, 5), size 100.
        // Image 1: non-pinned, lifetime (1, 2), size 40 (overlaps image 0).
        // Image 2: non-pinned, lifetime (3, 4), size 50 (overlaps 0, must go after it).
        // Image 3: non-pinned, lifetime (6, 7), size 60 (disjoint from all, offset 0).
        // Image 4: pinned, lifetime (0, 7), size 80 (goes to allocation 1).
        // Image 5: external input, skipped.
        let mut sig = PipelineSignature::default();
        for lifetime in [(0, 5), (1, 2), (3, 4), (6, 7), (0, 7), (0, 0)] {
            sig.images.push(ImageSignature {
                lifetime,
                ..Default::default()
            });
        }
        sig.images[4].flags = ImageFlag::Pinned.into();
        sig.images[5].flags = ImageFlag::ExternalInput.into();

        let sizes: Vec<Vec<u64>> = vec![
            vec![100],
            vec![40],
            vec![50],
            vec![60],
            vec![80],
            vec![999], // ignored (external)
        ];
        let allocations = plan_allocations(&sig, &sizes, 16);

        let by_image = |alloc: &AllocationPlan, idx: usize| -> (u64, u64) {
            let seg = alloc.segments.iter().find(|s| s.image_idx == idx).unwrap();
            (seg.offset, seg.size)
        };
        assert_eq!(by_image(&allocations[0], 0), (0, 100));
        assert_eq!(by_image(&allocations[0], 1), (100, 40));
        assert_eq!(by_image(&allocations[0], 2), (100, 50));
        assert_eq!(by_image(&allocations[0], 3), (0, 60));
        assert_eq!(allocations[0].size, 150);
        assert_eq!(by_image(&allocations[1], 4), (0, 80));
        assert_eq!(allocations[1].size, 80);
        assert_eq!(allocations[0].segments.len(), 4);
        assert_eq!(allocations[1].segments.len(), 1);
    }

    #[test]
    fn allocation_subsegments_respect_alignment_and_order() {
        let mut sig = PipelineSignature::default();
        sig.images.push(ImageSignature::default());
        let allocations = plan_allocations(&sig, &[vec![32, 48, 16]], 16);
        assert_eq!(allocations[0].segments[0].subsegments, vec![
            MemorySubSegment { size: 32, offset: 0 },
            MemorySubSegment { size: 48, offset: 32 },
            MemorySubSegment { size: 16, offset: 80 },
        ]);
        assert_eq!(allocations[0].size, 96);
        assert_eq!(align_up(17, 16), 32);
    }

    #[test]
    fn full_v4_0_signature_plan_is_consistent() {
        let sig = get_pipeline_signature();
        let layout = build_descriptor_layout_plan(sig);
        assert_eq!(layout.bindings.len(), 112);
        assert!(layout.sampled_image_count > 0 && layout.storage_image_count > 0);

        let images = plan_images(sig, ext(1920, 1080), 0.75, 0);
        assert_eq!(images.len(), sig.images.len());
        assert_eq!(
            images.iter().filter(|i| i.subimages[0].external).count(),
            sig.images.iter().filter(|i| i.flags.intersects(ImageFlag::ExternalInput | ImageFlag::ExternalOutput)).count()
        );
        let sub_sizes: Vec<Vec<u64>> = images
            .iter()
            .map(|img| vec![4096; img.subimages.len()])
            .collect();
        let allocations = plan_allocations(sig, &sub_sizes, 4096);
        for alloc in &allocations {
            for seg in &alloc.segments {
                assert!(seg.offset % 4096 == 0);
                assert_eq!(seg.size, seg.subsegments.iter().map(|s| s.size).sum::<u64>());
                assert!(seg.offset + seg.size <= alloc.size);
            }
        }
        let total_segments = allocations[0].segments.len() + allocations[1].segments.len();
        assert_eq!(
            total_segments,
            sig.images.iter().filter(|i| !i.flags.intersects(ImageFlag::ExternalInput | ImageFlag::ExternalOutput)).count()
        );

        let stages = build_stage_plan(sig, ext(1920, 1080), 0.75, 8);
        assert_eq!(stages.len(), sig.stages.len());
        // Image 0 is the external input and must be included in stage barriers.
        assert!(stages[0].sampled_images.contains(&0));
        assert!(stages.iter().any(|s| s.substages.iter().any(|ss| ss.subiterations.iter().any(|si| si.skip))));
    }

    #[test]
    fn trans_cmdbuf_key_matches_upstream() {
        assert_eq!(trans_cmdbuf_key(3, 8), (false, 3));
        assert_eq!(trans_cmdbuf_key(3, 9), (true, (3u64 << 32) | 9));
        assert_eq!(trans_cmdbuf_key(0, 9), (true, 9));
    }
}
