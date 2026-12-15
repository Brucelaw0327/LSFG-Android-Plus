//! Pure, host-testable logic for the NNAPI post-process port.
//!
//! Ported 1:1 from the quantization helpers and per-preset kernel builders in
//! `nnapi_postprocess.cpp`. No NNAPI calls live here.

/// `lsfg_android::NpuPreset` (C++ `enum class ... : int`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NpuPreset {
    Off = 0,
    Sharpen = 1,
    DetailBoost = 2,
    ChromaClean = 3,
    GameCrisp = 4,
}

/// `lsfg_android::NnapiPostProcessConfig` with a C-compatible layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NnapiPostProcessConfig {
    pub preset: NpuPreset,
    pub upscale_factor: i32,
    pub amount: f32,
    pub radius: f32,
    pub threshold: f32,
    pub fp16: bool,
}

impl Default for NnapiPostProcessConfig {
    fn default() -> Self {
        Self {
            preset: NpuPreset::Off,
            upscale_factor: 1,
            amount: 0.5,
            radius: 1.0,
            threshold: 0.0,
            fp16: true,
        }
    }
}

// Quantization constants. Activated tensors: QUANT8_ASYMM 1/255, zp=0.
pub const ACT_SCALE: f32 = 1.0 / 255.0;
// Signed weights: QUANT8_ASYMM 1/64, zp=128. Byte b -> (b-128)/64.
// The C++ source uses 1/64 (not 1/128) so the sharpen center tap (1+amount)
// is representable up to ~1.98 instead of being clamped to ~0.99.
pub const WEIGHT_SCALE: f32 = 1.0 / 64.0;
pub const WEIGHT_ZERO: i32 = 128;
// Conv biases: INT32 with scale act_scale * weight_scale = 1/(255*64).
pub const WEIGHT_BIAS_SCALE: f32 = ACT_SCALE * WEIGHT_SCALE;

/// `quantize_weight`: round(v*64 + 128), clamped to [0,255].
pub fn quantize_weight(v: f32) -> u8 {
    let q = (v * 64.0 + 128.0).round();
    q.clamp(0.0, 255.0) as u8
}

/// `quantize_bias`: round(v * 255 * 64) in f64, saturated to i32.
pub fn quantize_bias(v: f32) -> i32 {
    let q = (v as f64 * 255.0 * 64.0).round();
    if q > i32::MAX as f64 {
        i32::MAX
    } else if q < i32::MIN as f64 {
        i32::MIN
    } else {
        q as i32
    }
}

/// Normalized 3x3 Gaussian blur, indexed row-major with dy in -1..=1 outer,
/// dx in -1..=1 inner: `idx = (dy+1)*3 + (dx+1)` (center index 4).
pub fn gaussian3x3(sigma: f32) -> [f32; 9] {
    let tw = 1.0 / (sigma * 2.0f32.sqrt());
    let mut blur = [0.0f32; 9];
    let mut sum = 0.0f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let d2 = (dx * dx + dy * dy) as f32;
            let g = (-d2 * tw * tw).exp();
            blur[((dy + 1) * 3 + (dx + 1)) as usize] = g;
            sum += g;
        }
    }
    for x in &mut blur {
        *x /= sum;
    }
    blur
}

/// Combined unsharp-mask depthwise kernel (RGB):
///   k[i] = -a * blur[i]; k[4] += 1 + a
/// where blur uses sigma = clamp(0.4 + radius, 0.4, 1.6), a = clamp(amount,0,1).
pub fn sharpen_kernel(amount: f32, radius: f32) -> [f32; 9] {
    let sigma = (0.4 + radius).clamp(0.4, 1.6);
    let blur = gaussian3x3(sigma);
    let a = amount.clamp(0.0, 1.0);
    let mut k = [0.0f32; 9];
    for i in 0..9 {
        k[i] = -a * blur[i];
    }
    k[4] += 1.0 + a;
    k
}

/// Normalized Gaussian used by the chroma-clean depthwise pass:
/// sigma = 0.7 + clamp(amount,0,1) * 0.6.
pub fn chroma_blur_kernel(amount: f32) -> [f32; 9] {
    let a = amount.clamp(0.0, 1.0);
    gaussian3x3(0.7 + a * 0.6)
}

/// 3x3 color matrix shared by `buildToneCurve` and `buildSaturation`:
///   s = 1 + 0.2 * clamp(amount,0,1)
///   out_rgb = M * in_rgb, with M built from the Rec.601 luma weights.
pub fn color_matrix(amount: f32) -> [[f32; 3]; 3] {
    let a = amount.clamp(0.0, 1.0);
    let s = 1.0 + 0.2 * a;
    let r = 0.299f32;
    let g = 0.587f32;
    let b = 0.114f32;
    [
        [s + (1.0 - s) * r, (1.0 - s) * g, (1.0 - s) * b],
        [(1.0 - s) * r, s + (1.0 - s) * g, (1.0 - s) * b],
        [(1.0 - s) * r, (1.0 - s) * g, s + (1.0 - s) * b],
    ]
}

/// DEPTHWISE_2D filter bytes, layout [1,3,3,4]. RGB channels get `k`, alpha
/// gets an identity kernel (center=1, border=0) so zero-padded edges don't
/// bleed semi-transparency into the output.
pub fn sharpen_filter_bytes(amount: f32, radius: f32) -> Vec<u8> {
    let k = sharpen_kernel(amount, radius);
    let mut bytes = vec![0u8; 1 * 3 * 3 * 4];
    for r in 0..3 {
        for c in 0..3 {
            let idx = r * 3 + c;
            let ident = if r == 1 && c == 1 { 1.0f32 } else { 0.0f32 };
            bytes[idx * 4 + 0] = quantize_weight(k[idx]);
            bytes[idx * 4 + 1] = quantize_weight(k[idx]);
            bytes[idx * 4 + 2] = quantize_weight(k[idx]);
            bytes[idx * 4 + 3] = quantize_weight(ident);
        }
    }
    bytes
}

/// DEPTHWISE_2D filter bytes for chroma clean: RGB get the Gaussian blur,
/// alpha identity.
pub fn chroma_filter_bytes(amount: f32) -> Vec<u8> {
    let blur = chroma_blur_kernel(amount);
    let mut bytes = vec![0u8; 1 * 3 * 3 * 4];
    for r in 0..3 {
        for c in 0..3 {
            let idx = r * 3 + c;
            let ident = if r == 1 && c == 1 { 1.0f32 } else { 0.0f32 };
            bytes[idx * 4 + 0] = quantize_weight(blur[idx]);
            bytes[idx * 4 + 1] = quantize_weight(blur[idx]);
            bytes[idx * 4 + 2] = quantize_weight(blur[idx]);
            bytes[idx * 4 + 3] = quantize_weight(ident);
        }
    }
    bytes
}

/// CONV_2D 1x1 filter bytes, layout [4,1,1,4]. RGB get the color matrix,
/// alpha is pass-through identity at [3*4+3].
pub fn color_conv_filter_bytes(amount: f32) -> Vec<u8> {
    let m = color_matrix(amount);
    let mut bytes = vec![quantize_weight(0.0); 4 * 1 * 1 * 4];
    for oc in 0..3 {
        for ic in 0..3 {
            bytes[oc * 4 + ic] = quantize_weight(m[oc][ic]);
        }
    }
    bytes[3 * 4 + 3] = quantize_weight(1.0);
    bytes
}

/// `buildToneCurve` parameters: a diagonal 1x1 CONV_2D with
///   gain = 1 + 0.15 * clamp(amount,0,1), bias = -0.5 * (gain - 1)
/// applied to RGB only; alpha is identity with zero bias.
/// Returns (filter_bytes[16], bias_values[4]).
pub fn tone_curve_params(amount: f32) -> (Vec<u8>, Vec<i32>) {
    let a = amount.clamp(0.0, 1.0);
    let gain = 1.0f32 + 0.15f32 * a;
    let bias = -0.5f32 * (gain - 1.0f32);
    let mut filter = vec![quantize_weight(0.0); 4 * 1 * 1 * 4];
    for oc in 0..3 {
        filter[oc * 4 + oc] = quantize_weight(gain);
    }
    filter[3 * 4 + 3] = quantize_weight(1.0);
    let mut bias_values = vec![0i32; 4];
    for v in bias_values.iter_mut().take(3) {
        *v = quantize_bias(bias);
    }
    (filter, bias_values)
}

/// Output dimensions after the configured upscale (1x or 2x).
pub fn output_size(width: u32, height: u32, config: &NnapiPostProcessConfig) -> (u32, u32) {
    let factor: u32 = if config.upscale_factor == 2 { 2 } else { 1 };
    (
        width.wrapping_mul(factor),
        height.wrapping_mul(factor),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantization_constants() {
        assert_eq!(quantize_weight(0.0), 128);
        assert_eq!(quantize_weight(1.0), 192); // (1*64)+128
        assert_eq!(quantize_weight(1.5), 224);
        assert_eq!(quantize_weight(-1.0), 64);
        assert_eq!(quantize_weight(-2.0), 0);
        assert_eq!(quantize_weight(2.0), 255); // clamped from 256
        assert_eq!(quantize_weight(3.0), 255);
        assert_eq!(quantize_bias(0.0), 0);
        assert_eq!(quantize_bias(1.0 / (255.0 * 64.0)), 1);
        assert_eq!(quantize_bias(-1.0 / (255.0 * 64.0)), -1);
        assert_eq!(quantize_bias(1.0), 255 * 64);
        assert_eq!(quantize_bias(1e12f32), i32::MAX);
        assert_eq!(quantize_bias(-1e12f32), i32::MIN);
        assert!((ACT_SCALE - 1.0 / 255.0).abs() < 1e-9);
        assert!((WEIGHT_SCALE - 1.0 / 64.0).abs() < 1e-9);
        assert!((WEIGHT_BIAS_SCALE - 1.0 / (255.0 * 64.0)).abs() < 1e-12);
        assert_eq!(WEIGHT_ZERO, 128);
    }

    #[test]
    fn gaussian_is_normalized_and_symmetric() {
        let g = gaussian3x3(1.0);
        let sum: f32 = g.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "sum={}", sum);
        assert_eq!(g[0], g[2]);
        assert_eq!(g[0], g[6]);
        assert_eq!(g[1], g[3]);
        assert!(g[4] > g[1]);
        assert!(g[0] > 0.0);
    }

    #[test]
    fn sharpen_kernel_shape() {
        let k = sharpen_kernel(0.5, 1.0);
        // Unsharp kernel sums to 1 (center bump cancels the removed blur).
        let sum: f32 = k.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum={}", sum);
        assert!(k[4] > 0.0);
        assert!(k[0] < 0.0); // borders are negative
        assert_eq!(k[0], k[2]);
        // amount=0 is a pure identity kernel.
        let id = sharpen_kernel(0.0, 1.0);
        assert!((id[4] - 1.0).abs() < 1e-6);
        for (i, &v) in id.iter().enumerate() {
            if i != 4 {
                assert!(v.abs() < 1e-6);
            }
        }
    }

    #[test]
    fn sharpen_filter_layout_and_alpha_identity() {
        let bytes = sharpen_filter_bytes(1.0, 1.0);
        assert_eq!(bytes.len(), 36);
        // Alpha (index 3 of each 4-byte group) is identity: center=192 (1.0),
        // others=128 (0.0).
        for r in 0..3 {
            for c in 0..3 {
                let a = bytes[(r * 3 + c) * 4 + 3];
                if r == 1 && c == 1 {
                    assert_eq!(a, quantize_weight(1.0));
                } else {
                    assert_eq!(a, quantize_weight(0.0));
                }
            }
        }
        // At full amount the center RGB tap is near the 1.98 cap, not ~0.99.
        assert!(bytes[4 * 4 + 0] > quantize_weight(1.5));
    }

    #[test]
    fn chroma_kernel_normalized() {
        let k = chroma_blur_kernel(0.5);
        let sum: f32 = k.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "sum={}", sum);
        let bytes = chroma_filter_bytes(0.5);
        assert_eq!(bytes.len(), 36);
        assert_eq!(bytes[4 * 4 + 3], quantize_weight(1.0));
    }

    #[test]
    fn color_matrix_identity_and_vivid() {
        let id = color_matrix(0.0);
        for oc in 0..3 {
            for ic in 0..3 {
                let expected = if oc == ic { 1.0 } else { 0.0 };
                assert!((id[oc][ic] - expected).abs() < 1e-6);
            }
        }
        let vivid = color_matrix(1.0);
        assert!((vivid[0][0] - 1.1402).abs() < 1e-3); // 1.2 + (-0.2)*0.299
        assert!((vivid[0][1] + 0.1174).abs() < 1e-3); // (-0.2)*0.587
        // r+g+b = 1, so each row sums to s + (1-s) = 1: luma preserved.
        for oc in 0..3 {
            let row: f32 = vivid[oc].iter().sum();
            assert!((row - 1.0).abs() < 1e-5, "row={}", row);
        }
        let bytes = color_conv_filter_bytes(0.0);
        assert_eq!(bytes.len(), 16);
        assert_eq!(bytes[3 * 4 + 3], quantize_weight(1.0));
        assert_eq!(bytes[0], quantize_weight(1.0));
    }

    #[test]
    fn tone_curve_structure() {
        let (f, b) = tone_curve_params(0.0);
        assert_eq!(f, color_conv_filter_bytes(0.0)); // identity at amount 0
        assert_eq!(b, vec![0, 0, 0, 0]);
        let (f, b) = tone_curve_params(1.0);
        assert_eq!(f[0], quantize_weight(1.15));
        assert_eq!(f[3 * 4 + 3], quantize_weight(1.0)); // alpha untouched
        assert_eq!(f[1], quantize_weight(0.0)); // off-diagonal zero
        assert!(b[0] < 0 && b[1] == b[0] && b[2] == b[0] && b[3] == 0);
    }

    #[test]
    fn size_and_preset_defaults() {
        let cfg = NnapiPostProcessConfig::default();
        assert_eq!(cfg.preset, NpuPreset::Off);
        assert_eq!(cfg.upscale_factor, 1);
        assert_eq!(output_size(640, 480, &cfg), (640, 480));
        let mut up = cfg;
        up.upscale_factor = 2;
        assert_eq!(output_size(640, 480, &up), (1280, 960));
        // Any factor other than 2 means no resize (C++ checks == 2).
        up.upscale_factor = 3;
        assert_eq!(output_size(640, 480, &up), (640, 480));
    }
}
