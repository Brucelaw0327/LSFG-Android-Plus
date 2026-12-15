#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LsfgAppliedPacing {
    int32_t target_fps_cap;
    int64_t ema_alpha_micro;
    int64_t outlier_ratio_micro;
    int64_t vsync_slack_ns;
    int32_t queue_depth;
} LsfgAppliedPacing;

LsfgAppliedPacing lsfg_render_apply_pacing(int32_t target_fps_cap,
                                           float ema_alpha,
                                           float outlier_ratio,
                                           float vsync_slack_ms,
                                           int32_t queue_depth);
uint32_t lsfg_render_capture_content_hash(void *ahb);
int lsfg_render_should_suppress(void *prev_ahb, uint32_t prev_w, uint32_t prev_h,
                                void *cur_ahb, uint32_t cur_w, uint32_t cur_h);
uint64_t lsfg_render_get_ahb_id(void *ahb);
const char *lsfg_render_gpu_method_name(int32_t method);
const char *lsfg_render_gpu_stage_name(int32_t stage);
int64_t lsfg_render_sleep_until_vsync(int64_t now_ns, int64_t deadline_ns,
                                      int64_t last_posted_ns, int64_t slot_budget_ns,
                                      int64_t period_ns, int64_t slack_ns);

#ifdef __cplusplus
}
#endif