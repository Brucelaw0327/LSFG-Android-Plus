//! Incremental Rust port of lsfg-vk-android/framegen, pure LSFG 4.0.
//!
//! Modules mirror the C++ layout: `common`, `core`, `pool`, `v4_0`.

pub mod c_api;
pub mod common;
pub mod core;
pub mod error;
pub mod pool;
pub mod v4_0;
pub mod vulkan;

pub use error::{CoreError, VulkanError};
pub use v4_0::{
    BindingSignature, BindingType, ColorSpace, ExtentOp, ExternalImage, Format, ImageFlag,
    ImageFlags, ImageSignature, PassFlag, PassFlags, PassSignature, PipelineSignature,
    PipelineSignatureBuilder, PushConstants, Resource, StageSignature, TransferFunction,
    UniformBuffer, V4Pipeline, V4PipelineConfig, V4PipelineContext, V4ShaderLibrary,
};
pub use vulkan::Vulkan;
