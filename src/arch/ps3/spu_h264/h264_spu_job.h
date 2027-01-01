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
  H264_SPU_CMD_STOP     = 0,
  H264_SPU_CMD_PACK_RSX = 2, /* 10-bit dither pack or 8-bit copy to RSX 'CELL' */
  H264_SPU_CMD_CABAC    = 3, /* CABAC syntax parser streaming to ring */
  H264_SPU_CMD_PIX_ROWS = 4, /* Full Stage A + MC + Intra + IDCT + Deblock wavefront */
};

/* Mailbox job descriptor (128 bytes aligned, matches SPU DMA rules) */
typedef struct h264_spu_job {
  uint32_t seq;
  uint32_t cmd;
  uint32_t width;       /* visible width (pack) or coded width */
  uint32_t height;      /* visible height (pack) or coded height */
  uint32_t mb_w;
  uint32_t mb_h;
  uint32_t bit_depth;
  uint32_t row_start;   /* PIX: first mb_y; PACK: first pixel row */
  uint32_t row_step;    /* PIX: mb_y stride (num_spes) */
  uint32_t row_end;     /* PACK: exclusive pixel row end */
  uint32_t num_spes;
  uint32_t band_y0;

  uint64_t data_ea[3];  /* src/cur frame Y, Cb, Cr */
  int32_t  linesize[3];
  int32_t  pad1;

  uint64_t dst_ea[3];   /* PACK destination ('CELL' 8-bit pool) */
  int32_t  dst_pitch[3];
  int32_t  pad2;

  uint64_t hdr_ea;      /* h264_spu_pix_hdr_t or h264_cabac_job_t */
  uint64_t row_tab_ea;
  uint64_t rec_ea;      /* PIX: abort word location in cabac_ctrl */
  uint64_t row_prog_ea;
} __attribute__((aligned(128))) h264_spu_job_t;

static inline uint32_t h264_spu_answer(uint32_t seq, uint32_t status)
{
  /* spu_thread_send_event delivers only the low 24 bits of data0 in ev.data_2 */
  return ((seq & 0xFFFFu) << 8) | (status & 0xFFu);
}

#endif
