#pragma once

// C ABI for the Rust lsfg-framegen port (pure LSFG 4.0).

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Loader returns a pointer to bytecode valid until the callback returns.
typedef const uint8_t *(*lsfg_shader_loader_cb)(const char *name,
                                                size_t *out_len,
                                                void *user_data);

// Thread-local last error message; valid until the next API error.
const char *lsfg_get_last_error(void);

void lsfg_set_pipeline_cache_path(const char *path);

int32_t lsfg_4_0_initialize(uint64_t device_uuid, int32_t is_hdr,
                            float flow_scale, uint64_t generation_count,
                            lsfg_shader_loader_cb loader, void *user_data);
int32_t lsfg_4_0_create_context(int32_t in0, int32_t in1, const int32_t *out_n,
                                size_t out_count, uint32_t width, uint32_t height,
                                int32_t format);
int32_t lsfg_4_0_create_context_from_ahb(void *in0, void *in1,
                                         void *const *out_n, size_t out_count,
                                         uint32_t width, uint32_t height,
                                         int32_t format);
int32_t lsfg_4_0_present_context(int32_t id, int32_t in_sem,
                                 const int32_t *out_sem, size_t out_sem_count,
                                 int32_t swap_inputs);
int32_t lsfg_4_0_delete_context(int32_t id);
void lsfg_4_0_finalize(void);
void lsfg_4_0_wait_idle(void);

#ifdef __cplusplus
}
#endif
