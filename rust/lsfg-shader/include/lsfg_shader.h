#pragma once

// C ABI for the pure LSFG 4.0 SPIR-V shader extraction/loading module.
// Matches upstream lsfg-vk 2.1.0 (library.cpp + patch.cpp).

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
    LSFG_SHADER_ERR_PATCH_FAILED = -3,
    LSFG_SHADER_ERR_WRITE_FAILED = -4,
};

typedef enum lsfg_shader_cache_source {
    LSFG_SHADER_CACHE_FULL = 0,
    LSFG_SHADER_CACHE_HALF = 1,
    LSFG_SHADER_CACHE_FP32_SPIRV = 2,
} lsfg_shader_cache_source;

uint32_t lsfg_shader_name_to_resource_id(const char *name);
uint32_t lsfg_shader_name_to_resource_id_fp16(const char *name);
uint32_t lsfg_shader_name_to_resource_id_fp32_spirv(const char *name);

bool lsfg_shader_fp16_available(const char *cache_dir);
bool lsfg_shader_half_variant_exists(const char *name);
bool lsfg_shader_fp32_spirv_available(const char *cache_dir);

// Returns a newly allocated buffer (release with lsfg_shader_free), or NULL on
// failure. On success *out_len is set to the buffer length.
uint8_t *lsfg_shader_load_cached_spirv(const char *cache_dir, uint32_t res_id,
                                       lsfg_shader_cache_source source,
                                       size_t *out_len);
uint8_t *lsfg_shader_load_spirv_by_name(const char *cache_dir, const char *name,
                                        size_t *out_len);
void lsfg_shader_free(uint8_t *ptr, size_t len);

// Extracts and patches all LSFG 4.0 shaders from lsfg-vk.dll into cache_dir
// as <name>.spv and half/<name>.spv.
// Returns LSFG_SHADER_OK or a negative LSFG_SHADER_ERR_* code.
int32_t lsfg_shader_extract_dll_to_spirv(const char *dll_path, const char *cache_dir);

#ifdef __cplusplus
}
#endif
