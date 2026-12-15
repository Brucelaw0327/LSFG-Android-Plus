#pragma once

// C ABI for the Rust port of nnapi_postprocess.cpp (NPU-only image
// post-processing via the Android NNAPI C API). No CPU fallback: configure()
// returns 0 unless a dedicated accelerator can compile the graph.

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LsfgNnapiPostProcessor LsfgNnapiPostProcessor;

// Mirrors lsfg_android::NpuPreset.
typedef enum LsfgNpuPreset {
    LSFG_NPU_PRESET_OFF = 0,
    LSFG_NPU_PRESET_SHARPEN = 1,
    LSFG_NPU_PRESET_DETAIL_BOOST = 2,
    LSFG_NPU_PRESET_CHROMA_CLEAN = 3,
    LSFG_NPU_PRESET_GAME_CRISP = 4,
} LsfgNpuPreset;

// Mirrors lsfg_android::NnapiPostProcessConfig (C layout, fp16 as int).
typedef struct LsfgNnapiPostConfig {
    int32_t preset;          // LsfgNpuPreset
    int32_t upscaleFactor;   // 1 or 2
    float amount;            // 0..1
    float radius;            // 0.5..2.0
    float threshold;         // 0..1 (reserved)
    int fp16;                // 0 or 1
} LsfgNnapiPostConfig;

LsfgNnapiPostProcessor *lsfg_nnapi_post_create(void);
void lsfg_nnapi_post_destroy(LsfgNnapiPostProcessor *self);

// Returns 1 when the graph is compiled and ready, 0 on failure.
int lsfg_nnapi_post_configure(LsfgNnapiPostProcessor *self,
                              uint32_t width, uint32_t height,
                              const LsfgNnapiPostConfig *config);

// Returns 1 on success, 0 if not ready / invalid arguments / execution failed.
int lsfg_nnapi_post_process_rgba8888(LsfgNnapiPostProcessor *self,
                                     const uint8_t *src, uint32_t srcStrideBytes,
                                     uint8_t *dst, uint32_t dstStrideBytes);

void lsfg_nnapi_post_reset(LsfgNnapiPostProcessor *self);
uint32_t lsfg_nnapi_post_output_width(const LsfgNnapiPostProcessor *self);
uint32_t lsfg_nnapi_post_output_height(const LsfgNnapiPostProcessor *self);
int lsfg_nnapi_post_ready(const LsfgNnapiPostProcessor *self);

#ifdef __cplusplus
}
#endif
