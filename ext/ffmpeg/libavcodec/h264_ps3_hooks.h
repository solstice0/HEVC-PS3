/*
 * FFmpeg libavcodec H.264 High 10 -> PS3 Cell SPU Offload Hook Interface
 *
 * Layout-identical to `src/arch/ps3/spu_h264/h264_spu_job.h`.
 *
 * Copyright (C) 2026 HEVC-PS3 Project
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation; either version 2.1 of the License, or
 * (at your option) any later version.
 */
#ifndef AVCODEC_H264_PS3_HOOKS_H
#define AVCODEC_H264_PS3_HOOKS_H

#include <stdint.h>

#define H264_SPU_MAX_REFS    16

enum {
  H264_MB_INTER       = 0,
  H264_MB_INTRA_4x4   = 1,
  H264_MB_INTRA_8x8   = 2,
  H264_MB_INTRA_16x16 = 3,
  H264_MB_INTRA_PCM   = 4,
};

#define H264_PART_L0       (1u << 0)
#define H264_PART_L1       (1u << 1)
#define H264_PART_WEIGHTED (1u << 2)

#define H264_BLK_DC_ONLY   (1u << 0)
#define H264_BLK_8X8       (1u << 1)
#define H264_BLK_I32       (1u << 2)

typedef struct h264_spu_row_entry {
  uint32_t off;
  uint32_t bytes;
} h264_spu_row_entry_t;

typedef struct h264_spu_recon_hdr {
  uint64_t ref_ea[2][H264_SPU_MAX_REFS][3];
  int32_t  ref_ls[2];
  int32_t  use_weight;
  int32_t  use_weight_chroma;
  int32_t  luma_log2_denom;
  int32_t  chroma_log2_denom;
  int16_t  luma_weight[2][H264_SPU_MAX_REFS][2];
  int16_t  chroma_weight[2][H264_SPU_MAX_REFS][2][2];
  int16_t  implicit_weight[H264_SPU_MAX_REFS][H264_SPU_MAX_REFS];
  uint8_t  pad[64];
} __attribute__((aligned(128))) h264_spu_recon_hdr_t;

typedef struct h264_rec_mb {
  uint8_t mb_type;
  uint8_t n_parts;
  uint8_t has_residual;
  uint8_t pad;
} h264_rec_mb_t;

typedef struct h264_rec_part {
  uint8_t flags;
  int8_t  ref0;
  int8_t  ref1;
  uint8_t x0;
  uint8_t y0;
  uint8_t w;
  uint8_t h;
  uint8_t pad;
  int16_t mv0x;
  int16_t mv0y;
  int16_t mv1x;
  int16_t mv1y;
} h264_rec_part_t;

typedef struct h264_rec_intra {
  uint16_t tl_avail;
  uint16_t tr_avail;
  uint8_t  modes[16];
  uint8_t  chroma_mode;
  uint8_t  pad[3];
} h264_rec_intra_t;

typedef struct h264_rec_blk {
  uint8_t flags;
  uint8_t blk_idx;
  uint8_t n_elems;
  uint8_t pad;
} h264_rec_blk_t;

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

typedef int (*ps3_h264_recon_cb_t)(void *opaque, const ps3_h264_recon_desc_t *desc);
typedef uint8_t *(*ps3_h264_rec_buf_cb_t)(void *opaque, uint32_t *out_cap,
                                          h264_spu_row_entry_t **out_row_tab,
                                          uint32_t mb_h);

#endif
