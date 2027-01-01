/*
 * Shared PPU <-> Cell SPU H.264 High 10 CABAC Syntax Offload ABI
 *
 * Adapted from TEE-Decoder-PS3 (LGPL-2.1-or-later, cabac_slice.h).
 * Record format is dense int16_t words, every record padded to 16-byte multiple.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 3 of the License, or
 * (at your option) any later version.
 */
#ifndef H264_CABAC_ABI_H
#define H264_CABAC_ABI_H

#include <stdint.h>

#define H264_CABAC_MAX_MB_W    128
#define H264_CABAC_MB_ROOM     1024u        /* int16_t slots reserved per MB before flush */
#define H264_CABAC_RING_BYTES  (2u << 20)   /* 2 MB power-of-2 streaming ring */
#define H264_CABAC_MAX_MB_H    128
#define H264_PIX_MAX_REFS      16

/* Slice types matching FFmpeg AV_PICTURE_TYPE_* */
#define H264_CABAC_SLICE_I     1
#define H264_CABAC_SLICE_P     2
#define H264_CABAC_SLICE_B     3

/* Status / error codes */
enum {
  H264_CABAC_OK           = 0,
  H264_CABAC_ERR_MBTYPE   = 1,
  H264_CABAC_ERR_REF      = 2,
  H264_CABAC_ERR_QP       = 3,
  H264_CABAC_ERR_OVERRUN  = 4,
  H264_CABAC_ERR_PARAMS   = 5,
  H264_CABAC_ERR_MVD      = 6,
  H264_CABAC_ERR_LEVEL    = 7,
  H264_CABAC_ERR_OVERFLOW = 8, /* |coeff| > int16_t; PPU falls back cleanly */
  H264_CABAC_ERR_ABORTED  = 9,
  H264_CABAC_ERR_BAD_JOB  = 10,
};

/* Per-MB header layout (32 int16_t = 64 bytes) */
enum {
  H264_MBH_ADDR,
  H264_MBH_TYPE,
  H264_MBH_CBP,
  H264_MBH_QP,
  H264_MBH_FLAGS,
  H264_MBH_CPRED,
  H264_MBH_SUB0,
  H264_MBH_SUB1,
  H264_MBH_SUB2,
  H264_MBH_SUB3,
  H264_MBH_REF0,
  H264_MBH_REF1,
  H264_MBH_REF2,
  H264_MBH_REF3,
  H264_MBH_NMVD,
  H264_MBH_CBF_LUMA,
  H264_MBH_CBF_CHROMA,
  H264_MBH_IPRED0, /* 4 int16_t: 16 x 4 bits (bit 3 = prev flag, bits 0..2 = rem) */
  H264_MBH_LEN = H264_MBH_IPRED0 + 4,
  H264_MBH_SIZE = 32
};

#define H264_MBF_OUT_T8   1
#define H264_MBF_OUT_PCM  2
#define H264_MBF_OUT_SKIP 4
#define H264_MBT_SKIP     (-1)

/* Dual cache-line (2 x 128 B) lock-free ring control block */
typedef struct h264_cabac_ctrl {
  /* Line 0: written ONLY by SPU via mfc_putf, read by PPU */
  volatile uint32_t wr_bytes;
  volatile uint32_t done;
  volatile uint32_t err;
  volatile uint32_t mbs;
  uint32_t pad0[28];

  /* Line 1: written ONLY by PPU, read by SPU via DMA when ring nears full */
  volatile uint32_t rd_bytes;
  volatile uint32_t abort;
  uint32_t pad1[30];
} __attribute__((aligned(128))) h264_cabac_ctrl_t;

/* Per-row offset table written by CABAC SPE 0, polled by pixel SPEs 1..5 */
typedef struct h264_cabac_row_entry {
  volatile uint32_t off;    /* monotonic byte offset inside ring (mask with ring_bytes-1) */
  volatile uint32_t bytes;  /* total bytes of MB records for this row */
  volatile uint32_t done;   /* 0 = pending, 1 = ready, 2 = error */
  volatile uint32_t err;
} __attribute__((aligned(16))) h264_cabac_row_entry_t;

/* SPU CABAC job descriptor (128-byte aligned) */
typedef struct h264_cabac_job {
  int32_t  slice_type;           /* H264_CABAC_SLICE_I / P / B */
  int32_t  slice_qp;             /* raw sl->qscale (0..63 for 10-bit) */
  int32_t  cabac_init_idc;
  int32_t  num_ref_idx_l0;
  int32_t  num_ref_idx_l1;
  int32_t  transform_8x8_mode;
  int32_t  direct_8x8_inference;
  int32_t  mb_width;
  int32_t  mb_height;
  int32_t  bit_depth;            /* 10 */
  uint32_t data_off;             /* byte offset inside aligned data_ea (0..15) */
  uint32_t data_bytes;           /* valid slice RBSP bytes starting at data_off */
  uint32_t dma_bytes;            /* 16-byte aligned total DMA size from data_ea */
  uint32_t ring_bytes;           /* H264_CABAC_RING_BYTES */
  uint64_t data_ea;              /* 16-byte aligned base EA of slice bytes */
  uint64_t ring_ea;              /* 128-byte aligned ring base EA */
  uint64_t ctrl_ea;              /* 128-byte aligned h264_cabac_ctrl_t EA */
  uint64_t row_tab_ea;           /* 128-byte aligned h264_cabac_row_entry_t[mb_h] EA */
  uint64_t row_prog_ea;          /* 128-byte aligned pixel row progress (128B/row) EA */
  uint32_t pad[8];
} __attribute__((aligned(128))) h264_cabac_job_t;

/* Full-SPU Pixel + Stage A + Deblock frame header (128-byte aligned) */
typedef struct h264_spu_pix_hdr {
  int32_t  slice_type;           /* 1=I, 2=P, 3=B */
  int32_t  mb_w;
  int32_t  mb_h;
  int32_t  width;                /* coded width = mb_w * 16 */
  int32_t  height;               /* coded height = mb_h * 16 */
  int32_t  bit_depth;            /* 10 */
  int32_t  num_ref[2];
  int32_t  direct_spatial;
  int32_t  direct_8x8_inference;
  int32_t  transform_8x8_mode;
  int32_t  enable_deblock;
  int32_t  alpha_offset;         /* FFmpeg sl->slice_alpha_c0_offset (-12..12) */
  int32_t  beta_offset;          /* FFmpeg sl->slice_beta_offset (-12..12) */
  int32_t  x264_build_gt33;
  int32_t  write_col;            /* 1 if cur_pic is a reference picture */

  int32_t  use_weight;           /* 0=default, 1=explicit, 2=implicit */
  int32_t  use_weight_chroma;
  int32_t  luma_log2_denom;
  int32_t  chroma_log2_denom;
  int32_t  ref_ls[2];
  int32_t  cur_ls[2];
  int32_t  mb_stride;
  int32_t  b_stride;

  int32_t  col_present;
  int32_t  col_long_term;
  int32_t  col_mb_stride;
  int32_t  col_b_stride;

  uint32_t ring_bytes;
  uint32_t pad0[3];

  uint64_t ref_ea[2][H264_PIX_MAX_REFS][3];
  int16_t  ref_id[2][H264_PIX_MAX_REFS];
  int16_t  luma_weight[2][H264_PIX_MAX_REFS][2];
  int16_t  chroma_weight[2][H264_PIX_MAX_REFS][2][2];
  int16_t  implicit_weight[H264_PIX_MAX_REFS][H264_PIX_MAX_REFS];

  int32_t  dist_scale_factor[H264_PIX_MAX_REFS];
  int32_t  map_col_to_list0[2][H264_PIX_MAX_REFS];

  uint64_t col_mb_type_ea;
  uint64_t col_mv_ea[2];
  uint64_t col_ref_ea[2];

  uint64_t cur_data_ea[3];
  uint64_t cur_mb_type_ea;
  uint64_t cur_mv_ea[2];
  uint64_t cur_ref_ea[2];

  uint64_t ring_ea;
  uint64_t row_tab_ea;
  uint64_t row_prog_ea;
  uint64_t row_unfilt_ea;        /* mb_h rows x 8192 bytes (Y 16*mb_w + Cb 8*mb_w + Cr 8*mb_w) */
  uint64_t row_nb_ea;            /* mb_h rows x (128 * 64) bytes (bottom 4x4 row nb info) */

  uint8_t  scaling_matrix4[6][16];
  uint8_t  scaling_matrix8[2][64]; /* [0]=intra Y (cqm 0), [1]=inter Y (cqm 3) */
  uint8_t  chroma_qp_table[2][64];
} __attribute__((aligned(128))) h264_spu_pix_hdr_t;

#endif /* H264_CABAC_ABI_H */
