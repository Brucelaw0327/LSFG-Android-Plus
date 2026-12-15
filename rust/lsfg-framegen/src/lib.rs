//! Incremental Rust port of lsfg-vk-android/framegen.
//!
//! Modules mirror the C++ layout: `common`, `core`, `pool`, `v3_1`, and
//! later `v3_1p`.

pub mod c_api;
pub mod common;
pub mod core;
pub mod error;
pub mod pool;
pub mod v3_1;
pub mod v3_1p;
pub mod vulkan;

pub use error::{CoreError, VulkanError};
pub use vulkan::Vulkan;