#pragma once

#ifdef __cplusplus
extern "C" {
#endif

void lsfg_log_init_crash_reporter(const char *crash_path, const char *log_path);
void lsfg_ring_log(const char *tag, int level, const char *msg);

#ifdef __cplusplus
}
#endif
