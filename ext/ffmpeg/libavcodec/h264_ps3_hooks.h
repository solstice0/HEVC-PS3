/*
 * FFmpeg libavcodec H.264 High 10 -> PS3 Cell SPU Offload Hook Interface
 *
 * Layout-identical to `src/arch/ps3/spu_h264/h264_cabac_abi.h`.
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

#define H264_CABAC_SLICE_I     1
#define H264_CABAC_SLICE_P     2
#define H264_CABAC_SLICE_B     3
#define H264_PIX_MAX_REFS      16

typedef struct ps3_h264_full_slice_desc {
  int32_t        slice_type;
  int32_t        slice_qp;
  int32_t        cabac_init_idc;
  int32_t        mb_w;
  int32_t        mb_h;
  int32_t        width;
  int32_t        height;
  int32_t        bit_depth;
  int32_t        num_ref[2];
  int32_t        direct_spatial;
  int32_t        direct_8x8_inference;
  int32_t        transform_8x8_mode;
  int32_t        enable_deblock;
  int32_t        alpha_offset;
  int32_t        beta_offset;
  int32_t        x264_build_gt33;
  int32_t        write_col;
  int32_t        use_weight;
  int32_t        use_weight_chroma;
  int32_t        luma_log2_denom;
  int32_t        chroma_log2_denom;
  int32_t        ref_ls[2];
  int32_t        cur_ls[2];
  int32_t        mb_stride;
  int32_t        b_stride;
  int32_t        col_present;
  int32_t        col_long_term;
  int32_t        col_mb_stride;
  int32_t        col_b_stride;
  uint64_t       ref_ea[2][H264_PIX_MAX_REFS][3];
  int16_t        ref_id[2][H264_PIX_MAX_REFS];
  int16_t        luma_weight[2][H264_PIX_MAX_REFS][2];
  int16_t        chroma_weight[2][H264_PIX_MAX_REFS][2][2];
  int16_t        implicit_weight[H264_PIX_MAX_REFS][H264_PIX_MAX_REFS];
  int32_t        dist_scale_factor[H264_PIX_MAX_REFS];
  int32_t        map_col_to_list0[2][H264_PIX_MAX_REFS];
  uint64_t       col_mb_type_ea;
  uint64_t       col_mv_ea[2];
  uint64_t       col_ref_ea[2];
  uint64_t       cur_data_ea[3];
  uint64_t       cur_mb_type_ea;
  uint64_t       cur_mv_ea[2];
  uint64_t       cur_ref_ea[2];
  uint8_t        scaling_matrix4[6][16];
  uint8_t        scaling_matrix8[2][64];
  uint8_t        chroma_qp_table[2][64];
  const uint8_t *cabac_data;
  uint32_t       cabac_bytes;
} ps3_h264_full_slice_desc_t;

typedef int (*ps3_h264_full_slice_cb_t)(void *opaque, const ps3_h264_full_slice_desc_t *desc);

#endif
