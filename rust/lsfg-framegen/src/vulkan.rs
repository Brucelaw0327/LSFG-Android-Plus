//! Aggregated Vulkan state for LSFG 4.0.

use std::collections::HashMap;

use ash::vk;

use crate::core::Device;
use crate::error::VulkanError;
use crate::v4_0::{
    get_pipeline_signature, shader_resource_name, V4ShaderLibrary,
};

pub struct Vulkan {
    pub device: Device,
    pub generation_count: u64,
    pub flow_scale: f32,
    pub is_hdr: bool,
    pub library: V4ShaderLibrary,
}

impl Vulkan {
    pub fn new(
        device: Device,
        generation_count: u64,
        flow_scale: f32,
        is_hdr: bool,
        loader: impl Fn(&str) -> Vec<u8> + Send + Sync + 'static,
    ) -> Result<Self, VulkanError> {
        let library = load_shader_library(&device, &loader)?;
        Ok(Self {
            device,
            generation_count,
            flow_scale,
            is_hdr,
            library,
        })
    }
}

/// All shader names required by the v4.0 signature, including HBD variants
/// (`lsfg4.0-generate0/1/2`).
pub fn required_shader_names() -> Vec<String> {
    let mut names = Vec::new();
    for &(name, hbd_variant) in &get_pipeline_signature().shaders {
        if hbd_variant {
            for hbd in 0..=2 {
                names.push(shader_resource_name(name, true, hbd));
            }
        } else {
            names.push(name.to_owned());
        }
    }
    names
}

/// Collect all v4.0 SPIR-V modules through the loader callback.
///
/// The loader may return `half/<name>` (FP16) or `<name>` (FP32) payloads;
/// FP16 is preferred when the device supports `shaderFloat16`.
fn load_shader_library(
    device: &Device,
    loader: &impl Fn(&str) -> Vec<u8>,
) -> Result<V4ShaderLibrary, VulkanError> {
    let fp16 = device.supports_float16();
    let mut extracted: HashMap<String, Vec<u8>> = HashMap::new();
    for name in required_shader_names() {
        if fp16 {
            let half_name = format!("half/{name}");
            let bytes = loader(&half_name);
            if !bytes.is_empty() {
                extracted.insert(half_name, bytes);
                continue;
            }
        }
        let bytes = loader(&name);
        if !bytes.is_empty() {
            extracted.insert(name, bytes);
        }
    }
    for name in required_shader_names() {
        if !extracted.contains_key(&name)
            && !extracted.contains_key(&format!("half/{name}"))
        {
            return Err(VulkanError::new(
                vk::Result::ERROR_INITIALIZATION_FAILED,
                format!("LSFG 4.0 shader '{name}' not found in shader cache"),
            ));
        }
    }
    Ok(V4ShaderLibrary::from_extracted(extracted, fp16))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn required_shader_names_expand_hbd_variants() {
        let names = required_shader_names();
        assert!(names.contains(&"lsfg4.0-mipmaps1".to_owned()));
        assert!(names.contains(&"lsfg4.0-alpha0".to_owned()));
        assert!(names.contains(&"lsfg4.0-generate0".to_owned()));
        assert!(names.contains(&"lsfg4.0-generate1".to_owned()));
        assert!(names.contains(&"lsfg4.0-generate2".to_owned()));
        assert!(!names.contains(&"lsfg4.0-generate".to_owned()));
        let mut unique = names.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), names.len());
        assert_eq!(names.len(), 55);
    }
}
