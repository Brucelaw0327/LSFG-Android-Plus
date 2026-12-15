#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LsfgGpuPostProcessor LsfgGpuPostProcessor;

typedef struct LsfgGpuPostConfig {
    int32_t method;
    float sharpness;
    float strength;
} LsfgGpuPostConfig;

typedef struct LsfgGpuPostImage {
    uint64_t image;
    uint32_t width;
    uint32_t height;
    int32_t format;
} LsfgGpuPostImage;

LsfgGpuPostProcessor *lsfg_gpu_post_create(void);
void lsfg_gpu_post_destroy(LsfgGpuPostProcessor *self);
void lsfg_gpu_post_reset(LsfgGpuPostProcessor *self, uint64_t instance,
                         uint64_t device);
int lsfg_gpu_post_process(LsfgGpuPostProcessor *self, uint64_t instance,
                          uint64_t device, uint64_t compute_queue,
                          uint32_t compute_family_idx, uint64_t command_pool,
                          const LsfgGpuPostImage *src,
                          const LsfgGpuPostImage *dst,
                          const LsfgGpuPostConfig *config);

#ifdef __cplusplus
}
#endif
