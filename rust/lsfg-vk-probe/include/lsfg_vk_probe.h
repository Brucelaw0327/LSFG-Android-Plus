#pragma once

#ifdef __cplusplus
extern "C" {
#endif

int lsfg_vk_probe_shaders(const char *cache_dir);
int lsfg_vk_device_supports_float16(void);
int lsfg_vk_device_supports_vulkan_memory_model(void);

#ifdef __cplusplus
}
#endif
