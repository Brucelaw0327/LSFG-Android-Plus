#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int lsfg_nnapi_has_npu(void);
uint32_t lsfg_nnapi_accelerator_devices(void **out, uint32_t cap);
uint32_t lsfg_nnapi_summary(char *out, uint32_t cap);

#ifdef __cplusplus
}
#endif
