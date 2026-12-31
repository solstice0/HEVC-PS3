/*
 * PlayStation 3 Cell SPU H.264 High 10 Offload Pool Manager (PPU Side)
 *
 * Copyright (C) 2026 HEVC-PS3 Project
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 3 of the License, or
 * (at your option) any later version.
 */
#ifndef PS3_H264_SPU_H
#define PS3_H264_SPU_H

#include <stdint.h>
#include "spu_h264/h264_spu_job.h"

typedef struct ps3_h264_recon_desc {
  uint32_t width;
  uint32_t height;
  uint32_t mb_w;
  uint32_t mb_h;
  uint32_t bit_depth;
  uint8_t *data[3];
  int32_t  linesize[3];
  const h264_spu_recon_hdr_t *hdr;
  const h264_spu_row_entry_t *row_tab;
  const uint8_t              *rec_buf;
  uint32_t                    rec_bytes;
  uint32_t                    row_y0;
  uint32_t                    row_y1;
} ps3_h264_recon_desc_t;

typedef struct ps3_h264_spu_pool ps3_h264_spu_pool_t;

ps3_h264_spu_pool_t *ps3_h264_spu_create(int max_spes);
void ps3_h264_spu_destroy(ps3_h264_spu_pool_t *pool);
int  ps3_h264_spu_active_count(const ps3_h264_spu_pool_t *pool);

uint8_t *ps3_h264_spu_get_rec_buf(ps3_h264_spu_pool_t *pool, uint32_t *out_cap,
                                  h264_spu_row_entry_t **out_row_tab, uint32_t mb_h);

int  ps3_h264_spu_recon_frame(ps3_h264_spu_pool_t *pool,
                              const ps3_h264_recon_desc_t *desc);

void ps3_h264_spu_pack_rsx(ps3_h264_spu_pool_t *pool,
                           uint32_t width, uint32_t height,
                           uint8_t *const src_data[3], const int32_t src_linesize[3],
                           uint8_t *const dst_data[3], const int32_t dst_pitch[3]);

#endif
