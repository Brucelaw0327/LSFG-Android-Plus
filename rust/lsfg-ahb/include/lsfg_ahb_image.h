#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LsfgAhbImage {
    void *ahb;
    uint32_t owns_ahb;
    uint64_t image;
    uint64_t memory;
    uint32_t extent_width;
    uint32_t extent_height;
    int32_t format;
    int32_t exported_fd;
} LsfgAhbImage;

int lsfg_ahb_create_image(uint64_t instance, uint64_t physical_device,
                          uint64_t device, uint32_t w, uint32_t h,
                          int32_t format, LsfgAhbImage *out);
int lsfg_ahb_import_image(uint64_t instance, uint64_t physical_device,
                          uint64_t device, void *ahb, LsfgAhbImage *out);
void lsfg_ahb_destroy_image(uint64_t instance, uint64_t device,
                            LsfgAhbImage *img);

void lsfg_vk_init_in_slot_image_layout(uint64_t instance, uint64_t device,
                                       uint64_t queue, uint32_t family_idx,
                                       uint64_t command_pool, uint64_t image);
int lsfg_vk_copy_image(uint64_t instance, uint64_t device, uint64_t queue,
                       uint32_t family_idx, uint64_t command_pool,
                       uint64_t src_image, uint32_t src_w, uint32_t src_h,
                       uint64_t dst_image, uint32_t dst_w, uint32_t dst_h);
int lsfg_vk_copy_image_async(uint64_t instance, uint64_t device, uint64_t queue,
                             uint32_t family_idx, uint64_t command_pool,
                             uint64_t src_image, uint32_t src_w, uint32_t src_h,
                             uint64_t dst_image, uint32_t dst_w, uint32_t dst_h,
                             int32_t *out_sem_fd);
int lsfg_vk_blit_image(uint64_t instance, uint64_t device, uint64_t queue,
                       uint32_t family_idx, uint64_t command_pool,
                       uint64_t src_image, uint32_t src_w, uint32_t src_h,
                       uint64_t dst_image, uint32_t dst_w, uint32_t dst_h);

#ifdef __cplusplus
}
#endif