#pragma once

// C ABI for the Rust port of the pure shader-cache utilities from
// LSFG-Android-Application/app/src/main/cpp/android_shader_loader.cpp.
//
// Included by CMake when linking lsfg-shader staticlib alongside the existing
// C++ native code. Error codes mirror the C++ header.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    LSFG_SHADER_OK = 0,
    LSFG_SHADER_ERR_DLL_UNREADABLE = -1,
    LSFG_SHADER_ERR_MISSING_RESOURCE = -2,
    LSFG_SHADER_ERR_TRANSLATION_FAILED = -3,
    LSFG_SHADER_ERR_WRITE_FAILED = -4,
};

typedef enum lsfg_shader_cache_source {
    LSFG_SHADER_CACHE_DXBC = 0,
    LSFG_SHADER_CACHE_FP16_SPIRV = 1,
    LSFG_SHADER_CACHE_FP32_SPIRV = 2,
} lsfg_shader_cache_source;

void lsfg_shader_cap_spirv_version(uint8_t *spirv, size_t len);
bool lsfg_shader_rewrite_bindings_dense(uint8_t *spirv, size_t len);

uint32_t lsfg_shader_name_to_resource_id(const char *name);
uint32_t lsfg_shader_name_to_resource_id_fp16(const char *name);
uint32_t lsfg_shader_name_to_resource_id_fp32_spirv(const char *name);

bool lsfg_shader_fp16_available(const char *cache_dir);
bool lsfg_shader_fp32_spirv_available(const char *cache_dir);

// Returns a newly allocated buffer (release with lsfg_shader_free), or NULL on
// failure. On success *out_len is set to the buffer length.
uint8_t *lsfg_shader_load_cached_spirv(const char *cache_dir, uint32_t res_id,
                                       lsfg_shader_cache_source source,
                                       size_t *out_len);
void lsfg_shader_free(uint8_t *ptr, size_t len);

// Extracts shaders from a Lossless Scaling PE image into cache_dir.
// Returns LSFG_SHADER_OK or a negative LSFG_SHADER_ERR_* code.
int32_t lsfg_shader_extract_dll_to_spirv(const char *dll_path, const char *cache_dir);

#ifdef __cplusplus
}
#endif
