//! Rust port of LSFG-Android-Application/app/src/main/cpp/cpu_postprocess.cpp.
//!
//! Pure CPU RGBA post-processing presets plus a C ABI (see
//! include/lsfg_cpu_postprocess.h) used by the Android C++ bridge.

use std::os::raw::c_int;

pub const PRESET_OFF: i32 = 0;
pub const PRESET_ENHANCE_LUT: i32 = 1;
pub const PRESET_WARM: i32 = 2;
pub const PRESET_COOL: i32 = 3;
pub const PRESET_VIGNETTE: i32 = 4;
pub const PRESET_GAMER_SHARP: i32 = 5;
pub const PRESET_CINEMATIC: i32 = 6;

const PI: f32 = 3.14159265358979323846;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpuPostProcessConfig {
    pub preset: i32,
    pub strength: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub vignette: f32,
}

impl Default for CpuPostProcessConfig {
    fn default() -> Self {
        Self {
            preset: PRESET_OFF,
            strength: 0.5,
            saturation: 0.5,
            vibrance: 0.0,
            vignette: 0.0,
        }
    }
}

fn clamp01(v: f32) -> f32 {
    if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

fn clamp_u8(v: i32) -> u8 {
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u8
    }
}

fn contrast_tint(v: i32, gain: f32, tint: f32) -> u8 {
    let centered = v as f32 - 127.5;
    let out = 127.5 + centered * gain + tint * 255.0;
    clamp_u8(out.round() as i32)
}

pub struct CpuPostProcessor {
    cfg: CpuPostProcessConfig,
    last_w: u32,
    last_h: u32,
    lut_r: [u8; 256],
    lut_g: [u8; 256],
    lut_b: [u8; 256],
    vignette_mask: Vec<u16>,
}

impl Default for CpuPostProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuPostProcessor {
    pub fn new() -> Self {
        Self {
            cfg: CpuPostProcessConfig::default(),
            last_w: 0,
            last_h: 0,
            lut_r: [0; 256],
            lut_g: [0; 256],
            lut_b: [0; 256],
            vignette_mask: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.cfg = CpuPostProcessConfig::default();
        self.last_w = 0;
        self.last_h = 0;
        for i in 0..256 {
            self.lut_r[i] = i as u8;
            self.lut_g[i] = i as u8;
            self.lut_b[i] = i as u8;
        }
        self.vignette_mask.clear();
    }

    fn rebuild_lut(&mut self) {
        let s = clamp01(self.cfg.strength);
        let contrast = 1.0 + 0.30 * s;
        let mut r_tint = 0.0f32;
        let mut g_tint = 0.0f32;
        let mut b_tint = 0.0f32;
        match self.cfg.preset {
            PRESET_WARM => {
                r_tint = 0.06 * s;
                g_tint = 0.02 * s;
                b_tint = -0.06 * s;
            }
            PRESET_COOL => {
                r_tint = -0.06 * s;
                g_tint = 0.0 * s;
                b_tint = 0.06 * s;
            }
            PRESET_ENHANCE_LUT
            | PRESET_GAMER_SHARP
            | PRESET_VIGNETTE
            | PRESET_CINEMATIC
            | PRESET_OFF => {}
            _ => {}
        }
        for i in 0..256 {
            self.lut_r[i] = contrast_tint(i as i32, contrast, r_tint);
            self.lut_g[i] = contrast_tint(i as i32, contrast, g_tint);
            self.lut_b[i] = contrast_tint(i as i32, contrast, b_tint);
        }
    }

    pub fn configure(&mut self, width: u32, height: u32, config: &CpuPostProcessConfig) -> bool {
        self.cfg = *config;
        self.rebuild_lut();

        if width != self.last_w || height != self.last_h || self.vignette_mask.is_empty() {
            self.last_w = width;
            self.last_h = height;
            let count = width as usize * height as usize;
            self.vignette_mask = vec![256u16; count];
            if self.cfg.vignette > 0.0001 && width > 0 && height > 0 {
                let cx = (width - 1) as f32 * 0.5;
                let cy = (height - 1) as f32 * 0.5;
                let norm = 1.0 / (cx * cx + cy * cy).sqrt();
                let strength = clamp01(self.cfg.vignette);
                for y in 0..height {
                    let dy = (y as f32 - cy) * norm;
                    for x in 0..width {
                        let dx = (x as f32 - cx) * norm;
                        let r = (dx * dx + dy * dy).sqrt().min(1.0);
                        let t = ((r - 0.6) / 0.4).max(0.0);
                        let darken = 1.0 - strength * (1.0 - (PI * 0.5 * t).cos());
                        self.vignette_mask[y as usize * width as usize + x as usize] =
                            (darken * 256.0).round() as u16;
                    }
                }
            }
        }
        self.cfg.preset != PRESET_OFF
            || self.cfg.vignette > 0.0001
            || self.cfg.saturation != 0.5
            || self.cfg.vibrance > 0.0001
    }

    /// Process RGBA rows. Mirrors CpuPostProcessor::process including in-place
    /// (src == dst) operation.
    ///
    /// Safety: src/dst must point to at least h * stride readable/writable bytes.
    pub unsafe fn process(
        &self,
        src: *const u8,
        src_stride: u32,
        dst: *mut u8,
        dst_stride: u32,
        w: u32,
        h: u32,
    ) -> bool {
        if self.cfg.preset == PRESET_OFF
            && self.cfg.vignette <= 0.0001
            && self.cfg.saturation == 0.5
            && self.cfg.vibrance <= 0.0001
        {
            return false;
        }

        let sat = 1.0 + (self.cfg.saturation - 0.5) * 0.6;
        let do_sat = (sat - 1.0).abs() > 0.005;
        let vibr = clamp01(self.cfg.vibrance);
        let do_vibr = vibr > 0.005;
        let do_vignette = !self.vignette_mask.is_empty() && self.cfg.vignette > 0.0001;
        let do_cinematic = self.cfg.preset == PRESET_CINEMATIC;
        let do_sharp = self.cfg.preset == PRESET_GAMER_SHARP;
        let sharp_amount = clamp01(self.cfg.strength);
        let amount_fixed = (sharp_amount * 256.0).round() as i32;
        let mut blur_row = if do_sharp {
            vec![0u8; w as usize * 4]
        } else {
            Vec::new()
        };

        for y in 0..h {
            let src_row = src.add((y * src_stride) as usize);
            let dst_row = dst.add((y * dst_stride) as usize);

            if do_sharp {
                let row_up = src.add((if y == 0 { 0 } else { y - 1 }) as usize * src_stride as usize);
                let row_down = src.add((if y + 1 >= h { y } else { y + 1 }) as usize * src_stride as usize);
                for x in 0..w {
                    let xl = if x == 0 { 0 } else { x - 1 };
                    let xr = if x + 1 >= w { x } else { x + 1 };
                    for ch in 0..3u32 {
                        let c = ch as usize;
                        let sum = *row_up.add((xl * 4) as usize + c) as i32
                            + ((*row_up.add((x * 4) as usize + c) as i32) << 1)
                            + *row_up.add((xr * 4) as usize + c) as i32
                            + ((*src_row.add((xl * 4) as usize + c) as i32) << 1)
                            + ((*src_row.add((x * 4) as usize + c) as i32) << 2)
                            + ((*src_row.add((xr * 4) as usize + c) as i32) << 1)
                            + *row_down.add((xl * 4) as usize + c) as i32
                            + ((*row_down.add((x * 4) as usize + c) as i32) << 1)
                            + *row_down.add((xr * 4) as usize + c) as i32;
                        blur_row[(x * 4) as usize + c] = (sum >> 4) as u8;
                    }
                    blur_row[(x * 4) as usize + 3] = *src_row.add((x * 4) as usize + 3);
                }
            }

            for x in 0..w {
                let base = (x * 4) as usize;
                let mut r = *src_row.add(base) as i32;
                let mut g = *src_row.add(base + 1) as i32;
                let mut b = *src_row.add(base + 2) as i32;
                let alpha = *src_row.add(base + 3);

                if do_sharp {
                    let br = blur_row[base] as i32;
                    let bg = blur_row[base + 1] as i32;
                    let bb = blur_row[base + 2] as i32;
                    r += ((r - br) * amount_fixed) >> 8;
                    g += ((g - bg) * amount_fixed) >> 8;
                    b += ((b - bb) * amount_fixed) >> 8;
                }

                r = self.lut_r[clamp_u8(r) as usize] as i32;
                g = self.lut_g[clamp_u8(g) as usize] as i32;
                b = self.lut_b[clamp_u8(b) as usize] as i32;

                if do_cinematic {
                    let y_luma = (77 * r + 150 * g + 29 * b) >> 8;
                    let t = y_luma as f32 / 255.0;
                    let s = clamp01(self.cfg.strength);
                    r = clamp_u8(r + ((t - 0.5) * 32.0 * s).round() as i32) as i32;
                    b = clamp_u8(b + (((1.0 - t) - 0.5) * 32.0 * s).round() as i32) as i32;
                    g = clamp_u8(g + ((t - 0.5) * 6.0 * s).round() as i32) as i32;
                }

                if do_sat || do_vibr {
                    let y_luma = (77 * r + 150 * g + 29 * b) >> 8;
                    let mut ss = sat;
                    if do_vibr {
                        let mx = r.max(g).max(b);
                        let mn = r.min(g).min(b);
                        let local_sat = if mx > 0 {
                            (mx - mn) as f32 / mx as f32
                        } else {
                            0.0
                        };
                        ss += vibr * 0.30 * (1.0 - local_sat);
                    }
                    r = clamp_u8(y_luma + ((r - y_luma) as f32 * ss).round() as i32) as i32;
                    g = clamp_u8(y_luma + ((g - y_luma) as f32 * ss).round() as i32) as i32;
                    b = clamp_u8(y_luma + ((b - y_luma) as f32 * ss).round() as i32) as i32;
                }

                if do_vignette {
                    let mask = self.vignette_mask[y as usize * w as usize + x as usize] as i32;
                    r = (r * mask) >> 8;
                    g = (g * mask) >> 8;
                    b = (b * mask) >> 8;
                }

                *dst_row.add(base) = clamp_u8(r);
                *dst_row.add(base + 1) = clamp_u8(g);
                *dst_row.add(base + 2) = clamp_u8(b);
                *dst_row.add(base + 3) = alpha;
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------
// C ABI for the C++ bridge (cpu_postprocess.cpp).
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LsfgCpuPostConfig {
    pub preset: i32,
    pub strength: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub vignette: f32,
}

#[no_mangle]
pub extern "C" fn lsfg_cpu_post_create() -> *mut CpuPostProcessor {
    Box::into_raw(Box::new(CpuPostProcessor::new()))
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_cpu_post_destroy(ptr: *mut CpuPostProcessor) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_cpu_post_reset(ptr: *mut CpuPostProcessor) {
    if let Some(p) = ptr.as_mut() {
        p.reset();
    }
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_cpu_post_configure(
    ptr: *mut CpuPostProcessor,
    width: u32,
    height: u32,
    config: *const LsfgCpuPostConfig,
) -> c_int {
    let Some(p) = ptr.as_mut() else { return 0 };
    let Some(cfg) = config.as_ref() else { return 0 };
    let cfg = CpuPostProcessConfig {
        preset: cfg.preset,
        strength: cfg.strength,
        saturation: cfg.saturation,
        vibrance: cfg.vibrance,
        vignette: cfg.vignette,
    };
    p.configure(width, height, &cfg) as c_int
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_cpu_post_process(
    ptr: *mut CpuPostProcessor,
    src: *const u8,
    src_stride: u32,
    dst: *mut u8,
    dst_stride: u32,
    w: u32,
    h: u32,
) -> c_int {
    let Some(p) = ptr.as_ref() else { return 0 };
    p.process(src, src_stride, dst, dst_stride, w, h) as c_int
}
