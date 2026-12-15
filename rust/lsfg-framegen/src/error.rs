use ash::vk;
use std::fmt;

/// Vulkan error carrying the failing VkResult, mirroring LSFG::vulkan_error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanError {
    pub result: vk::Result,
    pub message: String,
}

impl VulkanError {
    pub fn new(result: vk::Result, message: impl Into<String>) -> Self {
        Self { result, message: message.into() }
    }
}

impl fmt::Display for VulkanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (error {})", self.message, self.result.as_raw())
    }
}

impl std::error::Error for VulkanError {}

/// Error type for operations that can fail either on Vulkan calls or on
/// wrapper state validation (mirroring std::logic_error + vulkan_error).
#[derive(Debug)]
pub enum CoreError {
    Vulkan(VulkanError),
    Logic(&'static str),
    Runtime(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoreError::Vulkan(e) => write!(f, "{e}"),
            CoreError::Logic(msg) => write!(f, "{msg}"),
            CoreError::Runtime(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for CoreError {}

impl From<VulkanError> for CoreError {
    fn from(value: VulkanError) -> Self {
        Self::Vulkan(value)
    }
}
