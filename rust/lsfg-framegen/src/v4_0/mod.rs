//! LSFG 4.0 declarative pipeline signature and bindings, ported from
//! upstream lsfg-vk 2.1.0 `signature.hpp` and `pipelines/v4_0.cpp`.

pub mod context;
mod pipeline;
mod pipeline_plan;
mod signature;
mod v4_0_pipeline;

pub use pipeline::{
    shader_resource_name, ColorSpace, ExternalImage, PushConstants, TransferFunction,
    UniformBuffer, V4Pipeline, V4PipelineConfig, V4PipelineContext, V4ShaderLibrary,
};
pub use pipeline_plan::{
    apply, build_descriptor_layout_plan, build_stage_plan, flow_extent, plan_allocations,
    plan_images, trans_cmdbuf_key, AllocationPlan, DescriptorBindingPlan, DescriptorKind,
    DescriptorLayoutPlan, ImagePlan, MemorySegment, MemorySubSegment, StagePlan, SubImagePlan,
    SubIterationPlan, SubStagePlan,
};
pub use signature::{
    BindingSignature, BindingType, ExtentOp, Format, ImageFlag, ImageFlags, ImageSignature,
    PassFlag, PassFlags, PassSignature, PipelineSignature, PipelineSignatureBuilder, Resource,
    StageSignature,
};
pub use v4_0_pipeline::{
    build_pipeline_signature, get_bindings, get_pipeline_signature, try_build_pipeline_signature,
};
