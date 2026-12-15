//! Port of the pure shader-cache logic from
//! LSFG-Android-Application/app/src/main/cpp/android_shader_loader.cpp.
//!
//! The DXBC translator itself is third-party C++ linked through a small C ABI
//! shim (dxbc_c_abi.cpp); PE resource extraction and the caching pipeline are
//! pure Rust. Behaviour matches the C++ reference implementation byte for byte.

pub mod pe;

use std::collections::HashMap;
use std::ffi::CStr;
#[cfg(target_os = "android")]
use std::ffi::CString;
use std::io::Write;
use std::os::raw::{c_char, c_int};

pub const SPIRV_MAGIC: u32 = 0x0723_0203;
pub const SPIRV_MAX_VERSION: u32 = 0x0001_0300;
pub const FP16_ID_OFFSET: u32 = 49;
pub const FP32_SPIRV_ID_OFFSET: u32 = 98;
pub const FP16_ID_MIN: u32 = 304;
pub const FP16_ID_MAX: u32 = 351;
pub const FP32_SPIRV_ID_MIN: u32 = 353;
pub const FP32_SPIRV_ID_MAX: u32 = 400;

/// Resource IDs used by both LSFG 3.1 and the 3.1P performance variant.
pub const RESOURCE_IDS: [u32; 48] = [
    255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269,
    270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284,
    285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299,
    300, 301, 302,
];

pub const K_OK: i32 = 0;
pub const K_ERR_DLL_UNREADABLE: i32 = -1;
pub const K_ERR_MISSING_RESOURCE: i32 = -2;
pub const K_ERR_TRANSLATION_FAILED: i32 = -3;
pub const K_ERR_WRITE_FAILED: i32 = -4;

/// Clamp the SPIR-V header version word to 1.3 (Vulkan 1.1 max). The dxvk
/// translator emits 1.6 which Mali rejects at JIT compile time.
pub fn cap_spirv_version(spirv: &mut [u8]) {
    if spirv.len() < 20 {
        return;
    }
    let mut ver = u32::from_le_bytes([spirv[4], spirv[5], spirv[6], spirv[7]]);
    if ver > SPIRV_MAX_VERSION {
        ver = SPIRV_MAX_VERSION;
        spirv[4..8].copy_from_slice(&ver.to_le_bytes());
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    UniformBuffer = 0,
    Sampler = 1,
    SampledImage = 2,
    StorageImage = 3,
    Unknown = 4,
}

/// Renumber Binding decorations to the framework's dense, type-grouped
/// descriptor layout: uniform buffer, samplers, sampled images, storage
/// images (ties broken by original binding, stable).
///
/// Returns false for malformed modules or if any binding cannot be classified
/// so the caller can skip the blob rather than corrupt the cache.
pub fn rewrite_spirv_bindings_dense(spirv: &mut [u8]) -> bool {
    if spirv.len() < 20 || (spirv.len() % 4) != 0 {
        return false;
    }
    let word_count = spirv.len() / 4;
    let mut words: Vec<u32> = (0..word_count)
        .map(|i| {
            let o = i * 4;
            u32::from_le_bytes([spirv[o], spirv[o + 1], spirv[o + 2], spirv[o + 3]])
        })
        .collect();
    if words[0] != SPIRV_MAGIC {
        return false;
    }

    const OP_TYPE_IMAGE: u32 = 25;
    const OP_TYPE_SAMPLER: u32 = 26;
    const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_FUNCTION: u32 = 54;
    const OP_VARIABLE: u32 = 59;
    const OP_DECORATE: u32 = 71;
    const DECORATION_BINDING: u32 = 33;

    struct BindingSite {
        value_word_index: usize,
        var_id: u32,
        orig_binding: u32,
        kind: Kind,
    }

    let mut type_kind: HashMap<u32, Kind> = HashMap::new();
    let mut ptr_pointee: HashMap<u32, u32> = HashMap::new();
    let mut var_type: HashMap<u32, u32> = HashMap::new();
    let mut sites: Vec<BindingSite> = Vec::with_capacity(32);

    let mut i = 5usize;
    while i < word_count {
        let header = words[i];
        let wc = ((header >> 16) & 0xFFFF) as usize;
        let op = header & 0xFFFF;
        if wc == 0 || i + wc > word_count {
            return false;
        }
        if op == OP_FUNCTION {
            break;
        }
        match op {
            OP_TYPE_SAMPLER => {
                if wc >= 2 {
                    type_kind.insert(words[i + 1], Kind::Sampler);
                }
            }
            OP_TYPE_IMAGE => {
                if wc >= 8 {
                    // sampled == 2 means storage image, otherwise sampled image
                    let kind = if words[i + 7] == 2 {
                        Kind::StorageImage
                    } else {
                        Kind::SampledImage
                    };
                    type_kind.insert(words[i + 1], kind);
                }
            }
            OP_TYPE_SAMPLED_IMAGE => {
                if wc >= 2 {
                    type_kind.insert(words[i + 1], Kind::SampledImage);
                }
            }
            OP_TYPE_STRUCT => {
                if wc >= 2 {
                    type_kind.insert(words[i + 1], Kind::UniformBuffer);
                }
            }
            OP_TYPE_POINTER => {
                if wc == 4 {
                    ptr_pointee.insert(words[i + 1], words[i + 3]);
                }
            }
            OP_VARIABLE => {
                if wc >= 4 {
                    var_type.insert(words[i + 2], words[i + 1]);
                }
            }
            OP_DECORATE => {
                if wc == 4 && words[i + 2] == DECORATION_BINDING {
                    sites.push(BindingSite {
                        value_word_index: i + 3,
                        var_id: words[i + 1],
                        orig_binding: words[i + 3],
                        kind: Kind::Unknown,
                    });
                }
            }
            _ => {}
        }
        i += wc;
    }

    for s in &mut sites {
        if let Some(ptr_ty) = var_type.get(&s.var_id) {
            if let Some(pointee) = ptr_pointee.get(ptr_ty) {
                if let Some(kind) = type_kind.get(pointee) {
                    s.kind = *kind;
                }
            }
        }
    }

    if sites.iter().any(|s| s.kind == Kind::Unknown) {
        return false;
    }

    sites.sort_by(|a, b| {
        (a.kind as u32, a.orig_binding).cmp(&(b.kind as u32, b.orig_binding))
    });

    for (k, s) in sites.iter().enumerate() {
        words[s.value_word_index] = k as u32;
    }

    for (i, w) in words.iter().enumerate() {
        let o = i * 4;
        spirv[o..o + 4].copy_from_slice(&w.to_le_bytes());
    }
    true
}

/// Maps a framegen shader name to its DXBC resource ID (255..302). Returns 0
/// for unknown names. Mirrors Extract::nameIdxTable in lsfg-vk-android.
pub fn shader_name_to_resource_id(name: &str) -> u32 {
    match name {
        "mipmaps" => 255,
        "alpha[0]" => 267,
        "alpha[1]" => 268,
        "alpha[2]" => 269,
        "alpha[3]" => 270,
        "beta[0]" => 275,
        "beta[1]" => 276,
        "beta[2]" => 277,
        "beta[3]" => 278,
        "beta[4]" => 279,
        "gamma[0]" => 257,
        "gamma[1]" => 259,
        "gamma[2]" => 260,
        "gamma[3]" => 261,
        "gamma[4]" => 262,
        "delta[0]" => 257,
        "delta[1]" => 263,
        "delta[2]" => 264,
        "delta[3]" => 265,
        "delta[4]" => 266,
        "delta[5]" => 258,
        "delta[6]" => 271,
        "delta[7]" => 272,
        "delta[8]" => 273,
        "delta[9]" => 274,
        "generate" => 256,
        "p_mipmaps" => 255,
        "p_alpha[0]" => 290,
        "p_alpha[1]" => 291,
        "p_alpha[2]" => 292,
        "p_alpha[3]" => 293,
        "p_beta[0]" => 298,
        "p_beta[1]" => 299,
        "p_beta[2]" => 300,
        "p_beta[3]" => 301,
        "p_beta[4]" => 302,
        "p_gamma[0]" => 280,
        "p_gamma[1]" => 282,
        "p_gamma[2]" => 283,
        "p_gamma[3]" => 284,
        "p_gamma[4]" => 285,
        "p_delta[0]" => 280,
        "p_delta[1]" => 286,
        "p_delta[2]" => 287,
        "p_delta[3]" => 288,
        "p_delta[4]" => 289,
        "p_delta[5]" => 281,
        "p_delta[6]" => 294,
        "p_delta[7]" => 295,
        "p_delta[8]" => 296,
        "p_delta[9]" => 297,
        "p_generate" => 256,
        _ => 0,
    }
}

/// FP16 SPIR-V resource ID (DXBC id + 49, valid range 304..351), else 0.
pub fn shader_name_to_resource_id_fp16(name: &str) -> u32 {
    let dxbc_id = shader_name_to_resource_id(name);
    if dxbc_id == 0 {
        return 0;
    }
    let fp16_id = dxbc_id + FP16_ID_OFFSET;
    if !(FP16_ID_MIN..=FP16_ID_MAX).contains(&fp16_id) {
        return 0;
    }
    fp16_id
}

/// FP32 SPIR-V resource ID (DXBC id + 98, valid range 353..400), else 0.
pub fn shader_name_to_resource_id_fp32_spirv(name: &str) -> u32 {
    let dxbc_id = shader_name_to_resource_id(name);
    if dxbc_id == 0 {
        return 0;
    }
    let fp32_id = dxbc_id + FP32_SPIRV_ID_OFFSET;
    if !(FP32_SPIRV_ID_MIN..=FP32_SPIRV_ID_MAX).contains(&fp32_id) {
        return 0;
    }
    fp32_id
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ShaderCache {
    Dxbc = 0,
    Fp16Spirv = 1,
    Fp32Spirv = 2,
}

impl Default for ShaderCache {
    fn default() -> Self {
        Self::Dxbc
    }
}

fn shaders_available_in(cache_dir: &str, subdir: &str, offset: u32, min: u32, max: u32) -> bool {
    for dxbc_id in RESOURCE_IDS {
        let id = dxbc_id + offset;
        if id < min || id > max {
            continue;
        }
        let path = if subdir.is_empty() {
            format!("{cache_dir}/{id}.spv")
        } else {
            format!("{cache_dir}/{subdir}/{id}.spv")
        };
        match std::fs::metadata(&path) {
            Ok(meta) if meta.len() >= 20 => {}
            _ => return false,
        }
    }
    true
}

/// True when the FP16 cache directory contains every shader in 304..351.
pub fn fp16_shaders_available(cache_dir: &str) -> bool {
    shaders_available_in(cache_dir, "fp16", FP16_ID_OFFSET, FP16_ID_MIN, FP16_ID_MAX)
}

/// True when the FP32 SPIR-V cache directory contains every shader in 353..400.
pub fn fp32_spirv_shaders_available(cache_dir: &str) -> bool {
    shaders_available_in(
        cache_dir,
        "fp32",
        FP32_SPIRV_ID_OFFSET,
        FP32_SPIRV_ID_MIN,
        FP32_SPIRV_ID_MAX,
    )
}

/// Read a cached SPIR-V file, capping its version on load. Returns an empty
/// vector on a missing/unreadable file.
pub fn load_cached_spirv(cache_dir: &str, res_id: u32, source: ShaderCache) -> Vec<u8> {
    let path = match source {
        ShaderCache::Fp16Spirv => format!("{cache_dir}/fp16/{res_id}.spv"),
        ShaderCache::Fp32Spirv => format!("{cache_dir}/fp32/{res_id}.spv"),
        ShaderCache::Dxbc => format!("{cache_dir}/{res_id}.spv"),
    };
    match std::fs::read(&path) {
        Ok(mut data) => {
            cap_spirv_version(&mut data);
            data
        }
        Err(_) => Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// DXBC -> SPIR-V extraction pipeline.
// ---------------------------------------------------------------------------

#[cfg(target_os = "android")]
const LOG_TAG: &str = "lsfg-extract";
const ANDROID_LOG_INFO: c_int = 4;
const ANDROID_LOG_ERROR: c_int = 6;

#[cfg(target_os = "android")]
extern "C" {
    fn lsfg_ring_log(tag: *const c_char, level: c_int, msg: *const c_char);
}

extern "C" {
    fn lsfg_dxbc_translate(
        bytecode: *const u8,
        len: usize,
        out: *mut *mut u8,
        out_len: *mut usize,
        err: *mut c_char,
        err_len: usize,
    ) -> i32;
    fn lsfg_dxbc_free(ptr: *mut u8, len: usize);
}

fn log_line(level: c_int, msg: &str) {
    #[cfg(target_os = "android")]
    unsafe {
        let tag = CString::new(LOG_TAG).unwrap();
        let cmsg = CString::new(msg.replace('\0', " ")).unwrap_or_else(|_| CString::new("").unwrap());
        lsfg_ring_log(tag.as_ptr(), level, cmsg.as_ptr());
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (level, msg);
    }
}

fn log_info(msg: &str) {
    log_line(ANDROID_LOG_INFO, msg);
}

fn log_error(msg: &str) {
    log_line(ANDROID_LOG_ERROR, msg);
}

fn translate_dxbc(bytecode: &[u8]) -> Result<Vec<u8>, String> {
    let mut out: *mut u8 = std::ptr::null_mut();
    let mut out_len: usize = 0;
    let mut err_buf = [0 as c_char; 256];
    let rc = unsafe {
        lsfg_dxbc_translate(
            bytecode.as_ptr(),
            bytecode.len(),
            &mut out,
            &mut out_len,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    let err_msg = unsafe {
        if err_buf[0] == 0 {
            String::new()
        } else {
            CStr::from_ptr(err_buf.as_ptr()).to_string_lossy().into_owned()
        }
    };
    if rc != 0 {
        if !out.is_null() {
            unsafe { lsfg_dxbc_free(out, out_len) };
        }
        return Err(if err_msg.is_empty() {
            "translation failed".to_string()
        } else {
            err_msg
        });
    }
    let mut spirv = if out.is_null() || out_len == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(out, out_len).to_vec() }
    };
    if !out.is_null() {
        unsafe { lsfg_dxbc_free(out, out_len) };
    }
    cap_spirv_version(&mut spirv);
    Ok(spirv)
}

fn write_file(path: &str, data: &[u8]) -> bool {
    match std::fs::File::create(path) {
        Ok(mut f) => f.write_all(data).is_ok(),
        Err(_) => false,
    }
}

fn mkdir_0700(path: &str) -> Result<(), i32> {
    use std::os::unix::fs::DirBuilderExt;
    match std::fs::DirBuilder::new().mode(0o700).create(path) {
        Ok(()) => Ok(()),
        Err(e) => {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                Ok(())
            } else {
                Err(e.raw_os_error().unwrap_or(0))
            }
        }
    }
}

/// Extract all shader resources from [dll_path] into [cache_dir].
/// Mirrors the original C++ extract_dll_to_spirv() error semantics.
pub fn extract_dll_to_spirv(dll_path: &str, cache_dir: &str) -> i32 {
    let data = match std::fs::read(dll_path) {
        Ok(d) => d,
        Err(_) => {
            log_error(&format!("ParsePEFromFile failed for {dll_path}"));
            return K_ERR_DLL_UNREADABLE;
        }
    };
    let blobs_by_res_id = match pe::parse_pe_resources(&data) {
        Ok(m) => m,
        Err(_) => {
            log_error(&format!("ParsePEFromFile failed for {dll_path}"));
            return K_ERR_DLL_UNREADABLE;
        }
    };

    for id in RESOURCE_IDS {
        if !blobs_by_res_id.contains_key(&id) {
            log_error(&format!(
                "Missing resource id {id} — is Lossless Scaling up to date?"
            ));
            return K_ERR_MISSING_RESOURCE;
        }
    }

    let mut translated = 0;
    for res_id in RESOURCE_IDS {
        let dxbc = &blobs_by_res_id[&res_id];
        let spirv = match translate_dxbc(dxbc) {
            Ok(s) => s,
            Err(e) => {
                log_error(&format!("DXBC→SPIR-V failed for resource {res_id}: {e}"));
                return K_ERR_TRANSLATION_FAILED;
            }
        };
        if spirv.is_empty() {
            log_error(&format!("Empty SPIR-V for resource {res_id}"));
            return K_ERR_TRANSLATION_FAILED;
        }
        let path = format!("{cache_dir}/{res_id}.spv");
        if !write_file(&path, &spirv) {
            log_error(&format!("Failed to write {path}"));
            return K_ERR_WRITE_FAILED;
        }
        translated += 1;
    }
    log_info(&format!(
        "Translated {translated} DXBC shaders into {cache_dir}"
    ));

    // FP16 SPIR-V variants: precompiled RCDATA at DXBC_id + 49.
    let fp16_dir = format!("{cache_dir}/fp16");
    if let Err(errno) = mkdir_0700(&fp16_dir) {
        log_error(&format!(
            "Failed to create FP16 cache dir {fp16_dir} (errno={errno}) — FP16 path disabled"
        ));
        return K_OK;
    }
    let mut fp16_cached = 0;
    let mut fp16_skipped = 0;
    for dxbc_id in RESOURCE_IDS {
        let fp16_id = dxbc_id + FP16_ID_OFFSET;
        let blob = match blobs_by_res_id.get(&fp16_id) {
            Some(b) => b,
            None => {
                fp16_skipped += 1;
                continue;
            }
        };
        let mut blob = blob.clone();
        if blob.len() < 4 || blob[0..4] != [0x03, 0x02, 0x23, 0x07] {
            fp16_skipped += 1;
            continue;
        }
        if !rewrite_spirv_bindings_dense(&mut blob) {
            log_error(&format!(
                "FP16 SPIR-V binding rewrite failed for resource {fp16_id} — skipping"
            ));
            fp16_skipped += 1;
            continue;
        }
        let path = format!("{fp16_dir}/{fp16_id}.spv");
        if !write_file(&path, &blob) {
            log_error(&format!(
                "Failed to write FP16 cache {path} — FP16 path may be incomplete"
            ));
            fp16_skipped += 1;
            continue;
        }
        fp16_cached += 1;
    }
    log_info(&format!(
        "FP16 SPIR-V variants: {fp16_cached} cached, {fp16_skipped} skipped ({fp16_dir})"
    ));

    // FP32 SPIR-V variants: precompiled RCDATA at DXBC_id + 98.
    let fp32_dir = format!("{cache_dir}/fp32");
    if let Err(errno) = mkdir_0700(&fp32_dir) {
        log_error(&format!(
            "Failed to create FP32 SPIR-V cache dir {fp32_dir} (errno={errno}) — FP32 SPIR-V path disabled"
        ));
        return K_OK;
    }
    let mut fp32_cached = 0;
    let mut fp32_skipped = 0;
    for dxbc_id in RESOURCE_IDS {
        let fp32_id = dxbc_id + FP32_SPIRV_ID_OFFSET;
        let blob = match blobs_by_res_id.get(&fp32_id) {
            Some(b) => b,
            None => {
                fp32_skipped += 1;
                continue;
            }
        };
        let mut blob = blob.clone();
        if blob.len() < 4 || blob[0..4] != [0x03, 0x02, 0x23, 0x07] {
            fp32_skipped += 1;
            continue;
        }
        if !rewrite_spirv_bindings_dense(&mut blob) {
            log_error(&format!(
                "FP32 SPIR-V binding rewrite failed for resource {fp32_id} — skipping"
            ));
            fp32_skipped += 1;
            continue;
        }
        let path = format!("{fp32_dir}/{fp32_id}.spv");
        if !write_file(&path, &blob) {
            log_error(&format!(
                "Failed to write FP32 SPIR-V cache {path} — FP32 SPIR-V path may be incomplete"
            ));
            fp32_skipped += 1;
            continue;
        }
        fp32_cached += 1;
    }
    log_info(&format!(
        "FP32 SPIR-V variants: {fp32_cached} cached, {fp32_skipped} skipped ({fp32_dir})"
    ));
    K_OK
}

// ---------------------------------------------------------------------------
// C ABI for incremental integration into the C++ native build.
// ---------------------------------------------------------------------------

unsafe fn cstr_to_str<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    CStr::from_ptr(p).to_str().ok()
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_cap_spirv_version(spirv: *mut u8, len: usize) {
    if spirv.is_null() || len == 0 {
        return;
    }
    let data = std::slice::from_raw_parts_mut(spirv, len);
    cap_spirv_version(data);
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_rewrite_bindings_dense(
    spirv: *mut u8,
    len: usize,
) -> bool {
    if spirv.is_null() || len == 0 {
        return false;
    }
    let data = std::slice::from_raw_parts_mut(spirv, len);
    rewrite_spirv_bindings_dense(data)
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_name_to_resource_id(name: *const c_char) -> u32 {
    match cstr_to_str(name) {
        Some(s) => shader_name_to_resource_id(s),
        None => 0,
    }
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_name_to_resource_id_fp16(name: *const c_char) -> u32 {
    match cstr_to_str(name) {
        Some(s) => shader_name_to_resource_id_fp16(s),
        None => 0,
    }
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_name_to_resource_id_fp32_spirv(name: *const c_char) -> u32 {
    match cstr_to_str(name) {
        Some(s) => shader_name_to_resource_id_fp32_spirv(s),
        None => 0,
    }
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_fp16_available(cache_dir: *const c_char) -> bool {
    match cstr_to_str(cache_dir) {
        Some(s) => fp16_shaders_available(s),
        None => false,
    }
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_fp32_spirv_available(cache_dir: *const c_char) -> bool {
    match cstr_to_str(cache_dir) {
        Some(s) => fp32_spirv_shaders_available(s),
        None => false,
    }
}

/// Reads a cached SPIR-V file into a freshly allocated buffer.
/// Returns null on failure. Caller releases with lsfg_shader_free(ptr, len).
#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_load_cached_spirv(
    cache_dir: *const c_char,
    res_id: u32,
    source: u32,
    out_len: *mut usize,
) -> *mut u8 {
    if !out_len.is_null() {
        *out_len = 0;
    }
    let dir = match cstr_to_str(cache_dir) {
        Some(s) => s,
        None => return std::ptr::null_mut(),
    };
    let src = match source {
        0 => ShaderCache::Dxbc,
        1 => ShaderCache::Fp16Spirv,
        2 => ShaderCache::Fp32Spirv,
        _ => return std::ptr::null_mut(),
    };
    let data = load_cached_spirv(dir, res_id, src);
    if data.is_empty() {
        return std::ptr::null_mut();
    }
    let boxed = data.into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut u8;
    if !out_len.is_null() {
        *out_len = len;
    }
    ptr
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_extract_dll_to_spirv(
    dll_path: *const c_char,
    cache_dir: *const c_char,
) -> i32 {
    let dll = if dll_path.is_null() {
        return K_ERR_DLL_UNREADABLE;
    } else {
        CStr::from_ptr(dll_path).to_string_lossy().into_owned()
    };
    let dir = if cache_dir.is_null() {
        return K_ERR_WRITE_FAILED;
    } else {
        CStr::from_ptr(cache_dir).to_string_lossy().into_owned()
    };
    extract_dll_to_spirv(&dll, &dir)
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let slice = std::ptr::slice_from_raw_parts_mut(ptr, len);
    drop(Box::from_raw(slice));
}
