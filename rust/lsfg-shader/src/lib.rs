//! Pure LSFG 4.0 SPIR-V shader extraction and patching.
//!
//! Port of the v4.0 shader library from upstream lsfg-vk 2.1.0
//! (`src/library.cpp`, `src/library/dll.cpp`, `src/library/patch.cpp`).
//! The RCDATA resources in `lsfg-vk.dll` are already SPIR-V 1.0 modules, so no
//! DXBC translation is involved. Binding decorations and the generate image
//! format are patched in place exactly as upstream does.

pub mod bindings;
pub mod pe;

use std::collections::HashMap;
use std::ffi::CStr;
#[cfg(target_os = "android")]
use std::ffi::CString;
use std::io::Write;
use std::os::raw::{c_char, c_int};

pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Upstream adds 30 to BASE2/LIBRARY resource IDs when halfPrecision is set.
pub const V4_HALF_PRECISION_ID_OFFSET: u32 = 30;

/// Embedded HDR mipmaps shader from upstream `shaders/LSFG40_Mipmaps.h`
/// (`lsfg4.0-mipmaps0`, 20984 bytes).
pub const V4_MIPMAPS0: &[u8] = include_bytes!("../data/LSFG40_Mipmaps.bin");

/// `BASE_LIBRARY_LSFG40` from upstream `library.cpp`.
pub const BASE_LIBRARY_LSFG40: &[(&str, u32)] = &[
    ("lsfg4.0-mipmaps1", 101),
    ("lsfg4.0-prepare", 102),
    ("lsfg4.0-generate", 103),
];

/// `BASE2_LIBRARY_LSFG40` from upstream `library.cpp` (dual precision).
pub const BASE2_LIBRARY_LSFG40: &[(&str, u32)] = &[
    ("lsfg4.0-alpha0", 104),
    ("lsfg4.0-alpha1", 105),
    ("lsfg4.0-alpha2", 106),
    ("lsfg4.0-alpha3", 107),
    ("lsfg4.0-alpha4", 108),
    ("lsfg4.0-alpha5", 109),
    ("lsfg4.0-beta0", 110),
    ("lsfg4.0-beta1", 111),
    ("lsfg4.0-beta2", 112),
    ("lsfg4.0-beta3", 113),
    ("lsfg4.0-beta4", 114),
];

/// `LIBRARY_LSFG40` from upstream `library.cpp` (bidirectional, dual precision).
pub const LIBRARY_LSFG40: &[(&str, &str, u32)] = &[
    ("lsfg4.0-gamma0.fwd", "lsfg4.0-gamma0.bwd", 115),
    ("lsfg4.0-gamma1.fwd", "lsfg4.0-gamma1.bwd", 116),
    ("lsfg4.0-gamma2.fwd", "lsfg4.0-gamma2.bwd", 117),
    ("lsfg4.0-gamma3.fwd", "lsfg4.0-gamma3.bwd", 118),
    ("lsfg4.0-gamma4.fwd", "lsfg4.0-gamma4.bwd", 119),
    ("lsfg4.0-gamma5.fwd", "lsfg4.0-gamma5.bwd", 120),
    ("lsfg4.0-gamma6.fwd", "lsfg4.0-gamma6.bwd", 121),
    ("lsfg4.0-delta0.fwd", "lsfg4.0-delta0.bwd", 122),
    ("lsfg4.0-delta1.fwd", "lsfg4.0-delta1.bwd", 123),
    ("lsfg4.0-delta2.fwd", "lsfg4.0-delta2.bwd", 124),
    ("lsfg4.0-delta3.fwd", "lsfg4.0-delta3.bwd", 125),
    ("lsfg4.0-delta4.fwd", "lsfg4.0-delta4.bwd", 126),
    ("lsfg4.0-delta5.fwd", "lsfg4.0-delta5.bwd", 127),
    ("lsfg4.0-epsilon0.fwd", "lsfg4.0-epsilon0.bwd", 128),
    ("lsfg4.0-epsilon1.fwd", "lsfg4.0-epsilon1.bwd", 129),
    ("lsfg4.0-epsilon2.fwd", "lsfg4.0-epsilon2.bwd", 130),
    ("lsfg4.0-epsilon3.fwd", "lsfg4.0-epsilon3.bwd", 131),
    ("lsfg4.0-epsilon4.fwd", "lsfg4.0-epsilon4.bwd", 132),
    ("lsfg4.0-epsilon5.fwd", "lsfg4.0-epsilon5.bwd", 133),
];

/// Full-precision v4.0 RCDATA IDs required in `lsfg-vk.dll` (101..133).
pub const V4_RESOURCE_IDS: [u32; 33] = [
    101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118,
    119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133,
];

/// Half-precision v4.0 RCDATA IDs required in `lsfg-vk.dll` (134..163).
pub const V4_HALF_RESOURCE_IDS: [u32; 30] = [
    134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151,
    152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163,
];

/// All 55 output shader names written for full precision (53 descriptorMap
/// entries with `lsfg4.0-generate` expanded to `generate0/1/2`).
pub const V4_SHADER_NAMES: &[&str] = &[
    "lsfg4.0-mipmaps0",
    "lsfg4.0-mipmaps1",
    "lsfg4.0-prepare",
    "lsfg4.0-generate0",
    "lsfg4.0-generate1",
    "lsfg4.0-generate2",
    "lsfg4.0-alpha0",
    "lsfg4.0-alpha1",
    "lsfg4.0-alpha2",
    "lsfg4.0-alpha3",
    "lsfg4.0-alpha4",
    "lsfg4.0-alpha5",
    "lsfg4.0-beta0",
    "lsfg4.0-beta1",
    "lsfg4.0-beta2",
    "lsfg4.0-beta3",
    "lsfg4.0-beta4",
    "lsfg4.0-gamma0.fwd",
    "lsfg4.0-gamma0.bwd",
    "lsfg4.0-gamma1.fwd",
    "lsfg4.0-gamma1.bwd",
    "lsfg4.0-gamma2.fwd",
    "lsfg4.0-gamma2.bwd",
    "lsfg4.0-gamma3.fwd",
    "lsfg4.0-gamma3.bwd",
    "lsfg4.0-gamma4.fwd",
    "lsfg4.0-gamma4.bwd",
    "lsfg4.0-gamma5.fwd",
    "lsfg4.0-gamma5.bwd",
    "lsfg4.0-gamma6.fwd",
    "lsfg4.0-gamma6.bwd",
    "lsfg4.0-delta0.fwd",
    "lsfg4.0-delta0.bwd",
    "lsfg4.0-delta1.fwd",
    "lsfg4.0-delta1.bwd",
    "lsfg4.0-delta2.fwd",
    "lsfg4.0-delta2.bwd",
    "lsfg4.0-delta3.fwd",
    "lsfg4.0-delta3.bwd",
    "lsfg4.0-delta4.fwd",
    "lsfg4.0-delta4.bwd",
    "lsfg4.0-delta5.fwd",
    "lsfg4.0-delta5.bwd",
    "lsfg4.0-epsilon0.fwd",
    "lsfg4.0-epsilon0.bwd",
    "lsfg4.0-epsilon1.fwd",
    "lsfg4.0-epsilon1.bwd",
    "lsfg4.0-epsilon2.fwd",
    "lsfg4.0-epsilon2.bwd",
    "lsfg4.0-epsilon3.fwd",
    "lsfg4.0-epsilon3.bwd",
    "lsfg4.0-epsilon4.fwd",
    "lsfg4.0-epsilon4.bwd",
    "lsfg4.0-epsilon5.fwd",
    "lsfg4.0-epsilon5.bwd",
];

/// All 49 half-precision output shader names (written under `half/`).
pub const V4_HALF_SHADER_NAMES: &[&str] = &[
    "lsfg4.0-alpha0",
    "lsfg4.0-alpha1",
    "lsfg4.0-alpha2",
    "lsfg4.0-alpha3",
    "lsfg4.0-alpha4",
    "lsfg4.0-alpha5",
    "lsfg4.0-beta0",
    "lsfg4.0-beta1",
    "lsfg4.0-beta2",
    "lsfg4.0-beta3",
    "lsfg4.0-beta4",
    "lsfg4.0-gamma0.fwd",
    "lsfg4.0-gamma0.bwd",
    "lsfg4.0-gamma1.fwd",
    "lsfg4.0-gamma1.bwd",
    "lsfg4.0-gamma2.fwd",
    "lsfg4.0-gamma2.bwd",
    "lsfg4.0-gamma3.fwd",
    "lsfg4.0-gamma3.bwd",
    "lsfg4.0-gamma4.fwd",
    "lsfg4.0-gamma4.bwd",
    "lsfg4.0-gamma5.fwd",
    "lsfg4.0-gamma5.bwd",
    "lsfg4.0-gamma6.fwd",
    "lsfg4.0-gamma6.bwd",
    "lsfg4.0-delta0.fwd",
    "lsfg4.0-delta0.bwd",
    "lsfg4.0-delta1.fwd",
    "lsfg4.0-delta1.bwd",
    "lsfg4.0-delta2.fwd",
    "lsfg4.0-delta2.bwd",
    "lsfg4.0-delta3.fwd",
    "lsfg4.0-delta3.bwd",
    "lsfg4.0-delta4.fwd",
    "lsfg4.0-delta4.bwd",
    "lsfg4.0-delta5.fwd",
    "lsfg4.0-delta5.bwd",
    "lsfg4.0-epsilon0.fwd",
    "lsfg4.0-epsilon0.bwd",
    "lsfg4.0-epsilon1.fwd",
    "lsfg4.0-epsilon1.bwd",
    "lsfg4.0-epsilon2.fwd",
    "lsfg4.0-epsilon2.bwd",
    "lsfg4.0-epsilon3.fwd",
    "lsfg4.0-epsilon3.bwd",
    "lsfg4.0-epsilon4.fwd",
    "lsfg4.0-epsilon4.bwd",
    "lsfg4.0-epsilon5.fwd",
    "lsfg4.0-epsilon5.bwd",
];

pub const K_OK: i32 = 0;
pub const K_ERR_DLL_UNREADABLE: i32 = -1;
pub const K_ERR_MISSING_RESOURCE: i32 = -2;
pub const K_ERR_PATCH_FAILED: i32 = -3;
pub const K_ERR_WRITE_FAILED: i32 = -4;

// ---------------------------------------------------------------------------
// Upstream patch.cpp port (line-for-line).
// ---------------------------------------------------------------------------

/// Port of `lsfgvk::patchBindings`.
///
/// Replaces every `OpDecorate` Binding literal >= 4 in module order with the
/// next value from `bindings`, requiring the count to match exactly.
pub fn patch_bindings(bytecode: &mut [u32], bindings: &[u32]) -> Result<(), String> {
    let mut count = 0usize;
    let mut i = 5usize;
    while i < bytecode.len() {
        let word = *bytecode
            .get(i)
            .ok_or_else(|| "truncated SPIR-V bytecode".to_string())?;
        if (word & 0xFFFF) == 71
            && *bytecode
                .get(i + 2)
                .ok_or_else(|| "truncated SPIR-V bytecode".to_string())?
                == 33
            && *bytecode
                .get(i + 3)
                .ok_or_else(|| "truncated SPIR-V bytecode".to_string())?
                >= 4
        {
            if count >= bindings.len() {
                return Err("Too little bindings provided".to_string());
            }
            bytecode[i + 3] = bindings[count];
            count += 1;
        }
        i += ((word >> 16) & 0xFFFF).max(1) as usize;
    }
    if count != bindings.len() {
        return Err("Too many bindings provided".to_string());
    }
    Ok(())
}

/// Port of `lsfgvk::patchGenerate`.
///
/// Inserts the two upstream words `{0x00000031, 0x00020011}` at word index 8
/// when `bytecode[8..10]` does not already match them, then sets word `i + 8`
/// of the first `OpTypeImage` (opcode 25) with non-zero sampled value to
/// 0x04 (variant 0), 0x0B (variant 1), or 0x02 (variant 2).
/// Upstream applies the three variants successively to the same bytecode.
pub fn patch_generate(bytecode: &mut Vec<u32>, variant: i32) {
    if bytecode.get(8) != Some(&0x0000_0031) || bytecode.get(9) != Some(&0x0002_0011) {
        bytecode.insert(8, 0x0000_0031);
        bytecode.insert(9, 0x0002_0011);
    }

    let mut i = 5usize;
    while i < bytecode.len() {
        let word = bytecode[i];
        if (word & 0xFFFF) == 25 && bytecode.get(i + 8).copied().unwrap_or(0) != 0 {
            let value = match variant {
                0 => 0x04,
                1 => 0x0B,
                2 => 0x02,
                _ => break,
            };
            bytecode[i + 8] = value;
            return;
        }
        i += ((word >> 16) & 0xFFFF).max(1) as usize;
    }
}

// ---------------------------------------------------------------------------
// v4.0 resource name / ID mapping.
// ---------------------------------------------------------------------------

/// Base RCDATA ID (101..133) for a v4.0 shader name, or 0 for unknown names
/// and the embedded `lsfg4.0-mipmaps0`.
pub fn shader_name_to_resource_id(name: &str) -> u32 {
    for (n, id) in BASE_LIBRARY_LSFG40 {
        if *n == name {
            return *id;
        }
    }
    for (n, id) in BASE2_LIBRARY_LSFG40 {
        if *n == name {
            return *id;
        }
    }
    for (fwd, bwd, id) in LIBRARY_LSFG40 {
        if *fwd == name || *bwd == name {
            return *id;
        }
    }
    match name {
        "lsfg4.0-generate0" | "lsfg4.0-generate1" | "lsfg4.0-generate2" => 103,
        _ => 0,
    }
}

/// Half-precision RCDATA ID (base + 30), or 0 for unknown names.
pub fn shader_name_to_resource_id_fp16(name: &str) -> u32 {
    let base = shader_name_to_resource_id(name);
    if base >= 104 && base <= 133 {
        base + V4_HALF_PRECISION_ID_OFFSET
    } else {
        0
    }
}

/// v4.0 has no separate FP32 SPIR-V resources; this equals
/// `shader_name_to_resource_id(name)`.
pub fn shader_name_to_resource_id_fp32_spirv(name: &str) -> u32 {
    shader_name_to_resource_id(name)
}

/// Reverse lookup: base RCDATA ID (101..133) -> primary shader name.
pub fn resource_id_to_shader_name(id: u32) -> Option<&'static str> {
    match id {
        101 => Some("lsfg4.0-mipmaps1"),
        102 => Some("lsfg4.0-prepare"),
        103 => Some("lsfg4.0-generate0"),
        _ => {
            for (n, rid) in BASE2_LIBRARY_LSFG40 {
                if *rid == id {
                    return Some(n);
                }
            }
            for (fwd, _, rid) in LIBRARY_LSFG40 {
                if *rid == id {
                    return Some(fwd);
                }
            }
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Extraction pipeline.
// ---------------------------------------------------------------------------

#[cfg(target_os = "android")]
const LOG_TAG: &str = "lsfg-extract";
const ANDROID_LOG_INFO: c_int = 4;
const ANDROID_LOG_ERROR: c_int = 6;

#[cfg(target_os = "android")]
extern "C" {
    fn lsfg_ring_log(tag: *const c_char, level: c_int, msg: *const c_char);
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

fn words_from_bytes(blob: &[u8]) -> Option<Vec<u32>> {
    if blob.len() < 20 || (blob.len() % 4) != 0 {
        return None;
    }
    Some(
        blob.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

fn bytes_from_words(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn patch_one(words: &mut Vec<u32>, name: &str) -> Result<(), String> {
    let b = bindings::get_bindings(name)
        .ok_or_else(|| format!("no upstream bindings for {name}"))?;
    patch_bindings(words, b)
}

/// Extract and patch all v4.0 shaders from `dll_path`, returning a map from
/// cache-relative name (`<name>` or `half/<name>`) to SPIR-V bytes.
///
/// Mirrors `ShaderLibrary::ShaderLibrary` in upstream `library.cpp` for both
/// `halfPrecision = false` (55 shaders) and `halfPrecision = true` (49 shaders).
pub fn extract_v4_shaders(dll_path: &str) -> Result<HashMap<String, Vec<u8>>, i32> {
    let data = std::fs::read(dll_path).map_err(|_| K_ERR_DLL_UNREADABLE)?;
    let resources = pe::parse_pe_resources(&data).map_err(|_| K_ERR_DLL_UNREADABLE)?;

    for &id in V4_RESOURCE_IDS.iter().chain(V4_HALF_RESOURCE_IDS.iter()) {
        if !resources.contains_key(&id) {
            log_error(&format!("Missing resource id {id} — is Lossless Scaling up to date?"));
            return Err(K_ERR_MISSING_RESOURCE);
        }
    }

    let mut by_id: HashMap<u32, Vec<u32>> = HashMap::with_capacity(63);
    for &id in V4_RESOURCE_IDS.iter().chain(V4_HALF_RESOURCE_IDS.iter()) {
        let words = words_from_bytes(&resources[&id]).ok_or_else(|| {
            log_error(&format!("Invalid SPIR-V resource {id}"));
            K_ERR_PATCH_FAILED
        })?;
        if words[0] != SPIRV_MAGIC {
            log_error(&format!("Bad SPIR-V magic in resource {id}"));
            return Err(K_ERR_PATCH_FAILED);
        }
        by_id.insert(id, words);
    }

    let mut out: HashMap<String, Vec<u8>> = HashMap::with_capacity(104);
    for (half, offset) in [(false, 0u32), (true, V4_HALF_PRECISION_ID_OFFSET)] {
        let prefix = if half { "half/" } else { "" };

        // BASE_LIBRARY_LSFG40 is shared by both precisions (no +30 offset).
        if !half {
            for (name, rid) in BASE_LIBRARY_LSFG40 {
                let mut words = by_id[rid].clone();
                patch_one(&mut words, name).map_err(|e| {
                    log_error(&format!("patchBindings for {name} (rid {rid}) failed: {e}"));
                    K_ERR_PATCH_FAILED
                })?;
                if *name == "lsfg4.0-generate" {
                    for variant in 0..3 {
                        patch_generate(&mut words, variant);
                        out.insert(
                            format!("{prefix}lsfg4.0-generate{variant}"),
                            bytes_from_words(&words),
                        );
                    }
                } else {
                    out.insert(format!("{prefix}{name}"), bytes_from_words(&words));
                }
            }
            // Embedded HDR mipmaps0 replaces the DLL shader; no patchBindings.
            out.insert("lsfg4.0-mipmaps0".to_string(), V4_MIPMAPS0.to_vec());
        }

        for (name, rid) in BASE2_LIBRARY_LSFG40 {
            let id = rid + offset;
            let mut words = by_id[&id].clone();
            patch_one(&mut words, name).map_err(|e| {
                log_error(&format!("patchBindings for {name} (rid {id}) failed: {e}"));
                K_ERR_PATCH_FAILED
            })?;
            out.insert(format!("{prefix}{name}"), bytes_from_words(&words));
        }

        for (name_a, name_b, rid) in LIBRARY_LSFG40 {
            let id = rid + offset;
            let mut words = by_id[&id].clone();
            patch_one(&mut words, name_a).map_err(|e| {
                log_error(&format!("patchBindings for {name_a} (rid {id}) failed: {e}"));
                K_ERR_PATCH_FAILED
            })?;
            out.insert(format!("{prefix}{name_a}"), bytes_from_words(&words));
            // Upstream calls patchBindings on the same bytecode for name_b.
            patch_one(&mut words, name_b).map_err(|e| {
                log_error(&format!("patchBindings for {name_b} (rid {id}) failed: {e}"));
                K_ERR_PATCH_FAILED
            })?;
            out.insert(format!("{prefix}{name_b}"), bytes_from_words(&words));
        }
    }
    Ok(out)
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

/// Extract all v4.0 shaders from `dll_path` into `<cache_dir>/<name>.spv` and
/// `<cache_dir>/half/<name>.spv`.
pub fn extract_dll_to_spirv(dll_path: &str, cache_dir: &str) -> i32 {
    let shaders = match extract_v4_shaders(dll_path) {
        Ok(s) => s,
        Err(code) => return code,
    };
    if let Err(errno) = mkdir_0700(cache_dir) {
        log_error(&format!("Failed to create cache dir {cache_dir} (errno={errno})"));
        return K_ERR_WRITE_FAILED;
    }
    if let Err(errno) = mkdir_0700(&format!("{cache_dir}/half")) {
        log_error(&format!("Failed to create half cache dir (errno={errno})"));
        return K_ERR_WRITE_FAILED;
    }
    for (name, bytes) in &shaders {
        let path = format!("{cache_dir}/{name}.spv");
        if !write_file(&path, bytes) {
            log_error(&format!("Failed to write {path}"));
            return K_ERR_WRITE_FAILED;
        }
    }
    log_info(&format!(
        "Extracted {} LSFG 4.0 SPIR-V shaders into {cache_dir}",
        shaders.len()
    ));
    K_OK
}

// ---------------------------------------------------------------------------
// Cache loading.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ShaderCache {
    /// Full precision (`<cache_dir>/<name>.spv`).
    Full = 0,
    /// Half precision (`<cache_dir>/half/<name>.spv`).
    Half = 1,
    /// Same as Full; v4.0 has no distinct FP32 SPIR-V RCDATA resources.
    Fp32Spirv = 2,
}

impl Default for ShaderCache {
    fn default() -> Self {
        Self::Full
    }
}

/// True when every full-precision v4.0 shader exists in `cache_dir`.
pub fn v4_shaders_available(cache_dir: &str) -> bool {
    V4_SHADER_NAMES
        .iter()
        .all(|n| has_cached_spirv(cache_dir, n))
}

/// True when every half-precision v4.0 shader exists in `cache_dir/half`.
pub fn fp16_shaders_available(cache_dir: &str) -> bool {
    V4_HALF_SHADER_NAMES
        .iter()
        .all(|n| has_cached_spirv(cache_dir, &format!("half/{n}")))
}

/// Upstream only provides half variants for alpha/beta/gamma/delta/epsilon;
/// mipmaps0/1, prepare and generate0/1/2 intentionally stay full precision.
pub fn has_half_variant(name: &str) -> bool {
    V4_HALF_SHADER_NAMES.contains(&name)
}

/// Same as `v4_shaders_available` (v4.0 has no separate FP32 cache).
pub fn fp32_spirv_shaders_available(cache_dir: &str) -> bool {
    v4_shaders_available(cache_dir)
}

fn has_cached_spirv(cache_dir: &str, rel_name: &str) -> bool {
    std::fs::metadata(format!("{cache_dir}/{rel_name}.spv"))
        .map(|m| m.len() >= 20)
        .unwrap_or(false)
}

/// Read a cached shader by its cache-relative name (e.g. `lsfg4.0-gamma0.fwd`
/// or `half/lsfg4.0-alpha0`). Returns an empty vector if missing.
pub fn load_cached_spirv_by_name(cache_dir: &str, name: &str) -> Vec<u8> {
    std::fs::read(format!("{cache_dir}/{name}.spv")).unwrap_or_default()
}

/// Read a cached shader by v4.0 RCDATA resource ID (101..133 or 134..163).
pub fn load_cached_spirv(cache_dir: &str, res_id: u32, source: ShaderCache) -> Vec<u8> {
    let id = if source == ShaderCache::Half && (101..=133).contains(&res_id) {
        res_id + V4_HALF_PRECISION_ID_OFFSET
    } else {
        res_id
    };
    let base = if id >= 134 && id <= 163 {
        id - V4_HALF_PRECISION_ID_OFFSET
    } else {
        id
    };
    let name = match resource_id_to_shader_name(base) {
        Some(n) => n,
        None => return Vec::new(),
    };
    let rel = if id >= 134 && id <= 163 {
        format!("half/{name}")
    } else {
        name.to_string()
    };
    load_cached_spirv_by_name(cache_dir, &rel)
}

// ---------------------------------------------------------------------------
// C ABI.
// ---------------------------------------------------------------------------

unsafe fn cstr_to_str<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    CStr::from_ptr(p).to_str().ok()
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_name_to_resource_id(name: *const c_char) -> u32 {
    cstr_to_str(name).map(shader_name_to_resource_id).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_name_to_resource_id_fp16(name: *const c_char) -> u32 {
    cstr_to_str(name).map(shader_name_to_resource_id_fp16).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_name_to_resource_id_fp32_spirv(name: *const c_char) -> u32 {
    cstr_to_str(name)
        .map(shader_name_to_resource_id_fp32_spirv)
        .unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_fp16_available(cache_dir: *const c_char) -> bool {
    cstr_to_str(cache_dir).map(fp16_shaders_available).unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_half_variant_exists(name: *const c_char) -> bool {
    cstr_to_str(name).map(has_half_variant).unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_fp32_spirv_available(cache_dir: *const c_char) -> bool {
    cstr_to_str(cache_dir)
        .map(fp32_spirv_shaders_available)
        .unwrap_or(false)
}

/// Reads a cached SPIR-V file into a freshly allocated buffer.
/// Returns null on failure. Caller releases with `lsfg_shader_free(ptr, len)`.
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
        0 => ShaderCache::Full,
        1 => ShaderCache::Half,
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

/// Reads a cached SPIR-V file by shader name (e.g. `lsfg4.0-gamma0.fwd` or
/// `half/lsfg4.0-alpha0`). Caller releases with `lsfg_shader_free`.
#[no_mangle]
pub unsafe extern "C" fn lsfg_shader_load_spirv_by_name(
    cache_dir: *const c_char,
    name: *const c_char,
    out_len: *mut usize,
) -> *mut u8 {
    if !out_len.is_null() {
        *out_len = 0;
    }
    let (dir, name) = match (cstr_to_str(cache_dir), cstr_to_str(name)) {
        (Some(d), Some(n)) => (d, n),
        _ => return std::ptr::null_mut(),
    };
    let data = load_cached_spirv_by_name(dir, name);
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
