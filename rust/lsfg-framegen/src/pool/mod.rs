//! Ports of framegen/src/pool/*.cpp plus the pure ConstantBuffer layout.

pub mod resource_pool;
pub mod shader_pool;

pub use resource_pool::ResourcePool;
pub use shader_pool::ShaderPool;

/// Uniform buffer data uploaded for each shader pass. Field order and padding
/// match the C++ ConstantBuffer struct (48 bytes, 4-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstantBuffer {
    pub input_offset: [u32; 2],
    pub first_iter: u32,
    pub first_iter_s: u32,
    pub advanced_color_kind: u32,
    pub hdr_support: u32,
    pub resolution_inv_scale: f32,
    pub timestamp: f32,
    pub ui_threshold: f32,
    pub pad: [u32; 3],
}

impl ConstantBuffer {
    pub fn new(
        is_hdr: bool,
        flow_scale: f32,
        timestamp: f32,
        first_iter: bool,
        first_iter_s: bool,
    ) -> Self {
        Self {
            input_offset: [0, 0],
            first_iter: u32::from(first_iter),
            first_iter_s: u32::from(first_iter_s),
            advanced_color_kind: if is_hdr { 2 } else { 0 },
            hdr_support: u32::from(is_hdr),
            resolution_inv_scale: flow_scale,
            timestamp,
            ui_threshold: 0.5,
            pad: [0, 0, 0],
        }
    }

    pub fn to_bytes(&self) -> [u8; 48] {
        let mut out = [0u8; 48];
        let mut off = 0usize;
        for v in self.input_offset.iter().chain(&[self.first_iter, self.first_iter_s,
            self.advanced_color_kind, self.hdr_support]) {
            out[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        for v in [self.resolution_inv_scale, self.timestamp, self.ui_threshold] {
            out[off..off + 4].copy_from_slice(&v.to_bits().to_le_bytes());
            off += 4;
        }
        for v in self.pad {
            out[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        out
    }
}

/// Cache key for a constant buffer in ResourcePool::getBuffer.
pub fn buffer_cache_key(timestamp: f32, first_iter: bool, first_iter_s: bool) -> u64 {
    let mut hash = timestamp.to_bits() as u64;
    hash |= u64::from(first_iter) << 32;
    hash |= u64::from(first_iter_s) << 33;
    hash
}

/// Cache key for a sampler in ResourcePool::getSampler.
pub fn sampler_cache_key(sampler_type: u32, compare: u32, is_white: bool) -> u64 {
    (sampler_type as u64) | ((compare as u64) << 8) | (u64::from(is_white) << 16)
}

#[cfg(test)]
mod tests {
    #[test]
    fn constant_buffer_size_is_48() {
        assert_eq!(std::mem::size_of::<super::ConstantBuffer>(), 48);
        assert_eq!(std::mem::align_of::<super::ConstantBuffer>(), 4);
    }
}