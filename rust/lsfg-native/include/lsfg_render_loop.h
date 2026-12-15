#pragma once

// C ABI for the Rust port of lsfg_render_loop.cpp.
// The C++ lsfg_render_loop.cpp is a thin bridge that converts the public
// C++ RenderLoopConfig into LsfgRenderLoopConfig and forwards every call here.

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    LSFG_RENDER_LOOP_OK = 0,
    LSFG_RENDER_LOOP_ALREADY_INIT = -40,
    LSFG_RENDER_LOOP_SESSION_FAILED = -41,
    LSFG_RENDER_LOOP_FRAMEGEN_FAILED = -42,
    LSFG_RENDER_LOOP_BUFFER_ALLOC = -43,
    LSFG_RENDER_LOOP_FRAMEGEN_DISABLED = 1,
};

// Explicit C field layout (booleans are uint8_t to avoid C/C++ bool ABI and
// padding ambiguity). Mirrors lsfg_android::RenderLoopConfig field by field.
typedef struct LsfgRenderLoopConfig {
    uint32_t width;
    uint32_t height;
    int32_t multiplier;
    float flow_scale;
    uint8_t performance;
    uint8_t hdr;
    uint8_t anti_artifacts;
    uint8_t framegen_fp16;
    uint8_t npu_post_processing;
    int32_t npu_preset;
    int32_t npu_upscale_factor;
    float npu_amount;
    float npu_radius;
    float npu_threshold;
    uint8_t npu_fp16;
    uint8_t cpu_post_processing;
    int32_t cpu_preset;
    float cpu_strength;
    float cpu_saturation;
    float cpu_vibrance;
    float cpu_vignette;
    uint8_t gpu_post_processing;
    int32_t gpu_stage;
    int32_t gpu_method;
    float gpu_upscale_factor;
    float gpu_sharpness;
    float gpu_strength;
    int32_t target_fps_cap;
    float ema_alpha;
    float outlier_ratio;
    float vsync_slack_ms;
    int32_t queue_depth;
} LsfgRenderLoopConfig;

int32_t lsfg_render_loop_init(const char *cache_dir,
                              const LsfgRenderLoopConfig *cfg);
void lsfg_render_loop_set_output_surface(void *win, uint32_t w, uint32_t h);
void lsfg_render_loop_push_frame(void *ahb, int64_t timestamp_ns);
void lsfg_render_loop_shutdown(void);

uint64_t lsfg_render_loop_get_generated_frame_count(void);
uint64_t lsfg_render_loop_get_posted_frame_count(void);
uint64_t lsfg_render_loop_get_unique_capture_count(void);
int32_t lsfg_render_loop_is_output_stalled(void);
uint32_t lsfg_render_loop_get_recent_post_intervals_ns(int64_t *out_intervals_ns,
                                                       uint32_t cap);
uint32_t lsfg_render_loop_get_profile_window_ns(int64_t *out, uint32_t cap);

void lsfg_render_loop_set_bypass(int32_t bypass);
void lsfg_render_loop_set_anti_artifacts(int32_t enabled);
void lsfg_render_loop_set_vsync_period_ns(int64_t period_ns);
void lsfg_render_loop_set_pacing_params(int32_t target_fps_cap, float ema_alpha,
                                        float outlier_ratio,
                                        float vsync_slack_ms,
                                        int32_t queue_depth);
void lsfg_render_loop_set_shizuku_timing_enabled(int32_t enabled);
void lsfg_render_loop_report_shizuku_timing(int64_t timestamp_ns,
                                            int64_t frame_time_ns,
                                            int64_t pacing_jitter_ns);

double lsfg_render_loop_get_average_queue_ms(void);
double lsfg_render_loop_get_average_latency_ms(void);

#ifdef __cplusplus
}
#endif
