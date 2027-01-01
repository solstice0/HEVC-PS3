/*
 * PlayStation 3 Cell SPU H.264 High 10 Offload Engine - Shared PPU/SPU ABI
 *
 * Designed for 10-bit (and 8-bit future) 4:2:0 progressive frame slices.
 * Supports Wavefront MB-row reconstruction (MC + Intra + I_PCM + IDCT 4x4/8x8)
 * and 10-bit BE -> 8-bit Bayer ordered dither packing to RSX 'CELL' memory.
 *
 * Copyright (C) 2026 HEVC-PS3 Project
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 3 of the License, or
 * (at your option) any later version.
 */
#ifndef H264_SPU_JOB_H
#define H264_SPU_JOB_H

#include <stdint.h>

#define H264_SPU_MAX_SPES    6
#define H264_SPU_EVENT_PORT  15
#define H264_SPU_MAX_REFS    16

/* Commands sent to spu_h264 worker threads */
enum {
  H264_SPU_CMD_STOP       = 0,
  H264_SPU_CMD_RECON_ROWS = 1, /* Wavefront MB-row recon (MC + Intra + I_PCM + IDCT) */
  H264_SPU_CMD_PACK_RSX   = 2, /* 10-bit BE -> 8-bit 2x2 Bayer dither pack to RSX */
  H264_SPU_CMD_CABAC      = 3, /* 10-bit CABAC syntax parser streaming to ring */
  H264_SPU_CMD_PIX_ROWS   = 4, /* Full Stage A + MC + Intra + IDCT + Deblock wavefront */
};

/* Macroblock record types */
enum {
  H264_MB_INTER       = 0,
  H264_MB_INTRA_4x4   = 1,
  H264_MB_INTRA_8x8   = 2,
  H264_MB_INTRA_16x16 = 3,
  H264_MB_INTRA_PCM   = 4,
};

/* Partition flags inside h264_rec_part_t */
#define H264_PART_L0       (1u << 0)
#define H264_PART_L1       (1u << 1)
#define H264_PART_WEIGHTED (1u << 2)

/* Residual block flags inside h264_rec_blk_t.flags */
#define H264_BLK_DC_ONLY   (1u << 0)
#define H264_BLK_8X8       (1u << 1)
#define H264_BLK_I32       (1u << 2)

typedef struct h264_spu_row_entry {
  uint32_t off;
  uint32_t bytes;
} h264_spu_row_entry_t; /* 8 bytes */

/* Frame-level header (DMA'd once per SPE, 128-byte aligned) */
typedef struct h264_spu_recon_hdr {
  uint64_t ref_ea[2][H264_SPU_MAX_REFS][3]; /* [list][ref_idx][Y/Cb/Cr] */
  int32_t  ref_ls[2];                       /* [0]=luma linesize, [1]=chroma uvlinesize */
  int32_t  use_weight;                      /* 0=default, 1=explicit, 2=implicit */
  int32_t  use_weight_chroma;
  int32_t  luma_log2_denom;
  int32_t  chroma_log2_denom;
  int16_t  luma_weight[2][H264_SPU_MAX_REFS][2];      /* [list][ref][0=w,1=off] */
  int16_t  chroma_weight[2][H264_SPU_MAX_REFS][2][2]; /* [list][ref][cb/cr][0=w,1=off] */
  int16_t  implicit_weight[H264_SPU_MAX_REFS][H264_SPU_MAX_REFS];
  uint8_t  pad[64];
} __attribute__((aligned(128))) h264_spu_recon_hdr_t;

/* Per-MB header (4 bytes) */
typedef struct h264_rec_mb {
  uint8_t mb_type;      /* H264_MB_* */
  uint8_t n_parts;      /* INTER: 1..16 partitions */
  uint8_t has_residual; /* 0 or 1 (if 1, uint32_t blk_mask + blocks follow) */
  uint8_t pad;
} h264_rec_mb_t;

/* Per-inter-partition record (16 bytes) */
typedef struct h264_rec_part {
  uint8_t flags;        /* H264_PART_* */
  int8_t  ref0;
  int8_t  ref1;
  uint8_t x0;           /* 0..12 luma */
  uint8_t y0;           /* 0..12 luma */
  uint8_t w;            /* 4, 8, 16 */
  uint8_t h;            /* 4, 8, 16 */
  uint8_t pad;
  int16_t mv0x;         /* quarter-pel */
  int16_t mv0y;
  int16_t mv1x;
  int16_t mv1y;
} h264_rec_part_t;

/* Intra MB payload (24 bytes) */
typedef struct h264_rec_intra {
  uint16_t tl_avail;    /* FFmpeg sl->topleft_samples_available */
  uint16_t tr_avail;    /* FFmpeg sl->topright_samples_available */
  uint8_t  modes[16];   /* 4x4: 0..15; 8x8: 0..3; 16x16: modes[0] */
  uint8_t  chroma_mode; /* FFmpeg sl->chroma_pred_mode */
  uint8_t  pad[3];
} h264_rec_intra_t;

/* Residual block header (4 bytes, followed by dc_val or coeffs) */
typedef struct h264_rec_blk {
  uint8_t flags;        /* H264_BLK_* */
  uint8_t blk_idx;      /* 0..15 luma (4x4, or 0,4,8,12 for 8x8), 16..19 Cb, 20..23 Cr */
  uint8_t n_elems;      /* 1 (DC), 16 (4x4), or 64 (8x8) */
  uint8_t pad;
} h264_rec_blk_t;

/* Mailbox job descriptor (128 bytes aligned, matches SPU DMA rules) */
typedef struct h264_spu_job {
  uint32_t seq;
  uint32_t cmd;
  uint32_t width;       /* visible width (pack) or coded width (recon) */
  uint32_t height;      /* visible height (pack) or coded height (recon) */
  uint32_t mb_w;
  uint32_t mb_h;
  uint32_t bit_depth;
  uint32_t row_start;   /* RECON: first mb_y; PACK: first pixel row */
  uint32_t row_step;    /* RECON: mb_y stride (num_spes) */
  uint32_t row_end;     /* RECON: exclusive mb_y end (0=mb_h); PACK: exclusive pixel row end */
  uint32_t num_spes;
  uint32_t band_y0;     /* RECON: first mb_y of current band (skips wait_row_prog here) */

  uint64_t data_ea[3];  /* src/cur frame Y, Cb, Cr */
  int32_t  linesize[3];
  int32_t  pad1;

  uint64_t dst_ea[3];   /* PACK destination ('CELL' 8-bit pool) */
  int32_t  dst_pitch[3];
  int32_t  pad2;

  uint64_t hdr_ea;      /* h264_spu_recon_hdr_t */
  uint64_t row_tab_ea;  /* h264_spu_row_entry_t[mb_h] */
  uint64_t rec_ea;      /* record buffer base */
  uint64_t row_prog_ea; /* uint32_t[mb_h] spaced by 128 B (32 uint32_t per row) */
} __attribute__((aligned(128))) h264_spu_job_t;

typedef struct h264_spu_prof {
  uint32_t total_ticks;
  uint32_t wait_ticks;
  uint32_t mc_ticks;
  uint32_t intra_ticks;
  uint32_t idct_ticks;
  uint32_t put_ticks;
  uint32_t mbs;
  uint32_t pad[1];
} __attribute__((aligned(32))) h264_spu_prof_t;

static inline uint32_t h264_spu_answer(uint32_t seq, uint32_t status)
{
  /* spu_thread_send_event delivers only the low 24 bits of data0 in ev.data_2 */
  return ((seq & 0xFFFFu) << 8) | (status & 0xFFu);
}

#endif
