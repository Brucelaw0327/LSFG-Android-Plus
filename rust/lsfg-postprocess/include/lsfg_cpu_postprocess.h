#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LsfgCpuPostProcessor LsfgCpuPostProcessor;

typedef struct LsfgCpuPostConfig {
    int32_t preset;
    float strength;
    float saturation;
    float vibrance;
    float vignette;
} LsfgCpuPostConfig;

LsfgCpuPostProcessor *lsfg_cpu_post_create(void);
void lsfg_cpu_post_destroy(LsfgCpuPostProcessor *self);
void lsfg_cpu_post_reset(LsfgCpuPostProcessor *self);
int lsfg_cpu_post_configure(LsfgCpuPostProcessor *self, uint32_t width,
                            uint32_t height, const LsfgCpuPostConfig *config);
int lsfg_cpu_post_process(LsfgCpuPostProcessor *self, const uint8_t *src,
                          uint32_t src_stride, uint8_t *dst,
                          uint32_t dst_stride, uint32_t w, uint32_t h);

#ifdef __cplusplus
}
#endif
