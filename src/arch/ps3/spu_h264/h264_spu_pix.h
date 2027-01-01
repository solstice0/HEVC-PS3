/*
 * Cell SPU H.264 High 10 Full Pixel Engine (Stage A + Recon + Deblock)
 *
 * Included at the bottom of h264_spu_recon.c under #ifdef __SPU__ so it
 * directly reuses the verified 10-bit SIMD MC, weighting, intra prediction,
 * IDCT, and async DMA helpers without duplication.
 *
 * Reads dense int16_t syntax records directly from the 2 MB CABAC ring
 * (published row-by-row by spu_h264_cabac.elf on SPE 0), performs MV
 * prediction, B_Direct (spatial & temporal), MC planning, dequantization
 * (including custom scaling matrices), MC/intra/IDCT, in-LS 10-bit
 * deblocking, and writes finalized pixels (+ optional colocated MV/ref/type
 * for reference frames) straight into FFmpeg's DPB buffers.
 *
 * Stage A/B motion & bS logic adapted from TEE-Decoder-PS3 (LGPL-2.1-or-later).
 *
 * Copyright (C) 2026 HEVC-PS3 Project
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 3 of the License, or
 * (at your option) any later version.
 */
#ifndef H264_SPU_PIX_H
#define H264_SPU_PIX_H

#include "h264_cabac_abi.h"

#define PIX_UNFILT_ROW_BYTES 8192u /* Y 128*32 + Cb 128*16 + Cr 128*16 */
#define PIX_NB_ROW_BYTES     (H264_CABAC_MAX_MB_W * 64u)

#define PIX_TAG_CABAC_RT 11
#define PIX_TAG_META     12
#define PIX_TAG_COL      13
#define PIX_TAG_DBK      14
#define PIX_TAG_DBK1     15

/* FFmpeg MB_TYPE_* flags needed for cur_pic.mb_type / col_mb_type */
#define FF_MB_TYPE_INTRA4x4   (1u << 0)
#define FF_MB_TYPE_INTRA16x16 (1u << 1)
#define FF_MB_TYPE_INTRA_PCM  (1u << 2)
#define FF_MB_TYPE_16x16      (1u << 3)
#define FF_MB_TYPE_16x8       (1u << 4)
#define FF_MB_TYPE_8x16       (1u << 5)
#define FF_MB_TYPE_8x8        (1u << 6)
#define FF_MB_TYPE_DIRECT2    (1u << 8)
#define FF_MB_TYPE_P0L0       (1u << 12)
#define FF_MB_TYPE_P1L0       (1u << 13)
#define FF_MB_TYPE_P0L1       (1u << 14)
#define FF_MB_TYPE_P1L1       (1u << 15)
#define FF_MB_TYPE_L0L1       (FF_MB_TYPE_P0L0 | FF_MB_TYPE_P1L0 | FF_MB_TYPE_P0L1 | FF_MB_TYPE_P1L1)
#define FF_MB_TYPE_SKIP       (1u << 17)
#define FF_MB_TYPE_8x8DCT     0x01000000u

enum { PMK_SKIP = 1, PMK_INTRA = 2, PMK_PCM = 4, PMK_I16 = 8, PMK_INXN = 16, PMK_T8 = 32 };

typedef struct pix_mbinfo {
  int16_t  mv[2][16][2];
  int16_t  refid[2][16];
  int8_t   ref[2][16];
  int8_t   ipred[16];
  uint8_t  kind;
  int8_t   qp;
  uint16_t nz;
  uint32_t ff_mb_type;
  uint8_t  pad[8];
} __attribute__((aligned(16))) pix_mbinfo_t; /* 256 bytes */

/* Bottom 4x4 row neighbor summary written to main RAM per MB (64 bytes) */
typedef struct pix_mb_bot {
  int16_t mv[2][4][2];
  int16_t refid[2][4];
  int8_t  ref[2][4];
  int8_t  ipred[4];
  uint8_t kind;
  int8_t  qp;
  uint8_t nz_bot;
  uint8_t pad;
} __attribute__((aligned(16))) pix_mb_bot_t; /* 64 bytes */

typedef struct pix_col_mb {
  uint32_t mb_type;
  int8_t   ref[2][4];
  int16_t  mv[2][4][2]; /* outer corners: (0,0),(3,0),(0,3),(3,3) */
} pix_col_mb_t;

typedef struct pix_blocks {
  const int16_t *luma4[16];
  const int16_t *luma8[4];
  const int16_t *cdc[2];
  const int16_t *cac[2][4];
  const int16_t *lumadc;
  const int16_t *pcm;
  const int16_t *mvd;
} __attribute__((aligned(16))) pix_blocks_t;

typedef struct pix_part {
  uint8_t x, y, w, h;
  int8_t  ref[2];
  int16_t mv[2][2];
} pix_part_t;

/* Local Store state for full pixel + deblock worker */
static h264_spu_pix_hdr_t ls_phdr __attribute__((aligned(128)));
static h264_cabac_row_entry_t ls_crt __attribute__((aligned(128)));

static pix_mbinfo_t ls_mbi_cur  __attribute__((aligned(16)));
static pix_mbinfo_t ls_mbi_left __attribute__((aligned(16)));
static pix_mb_bot_t ls_top_nb[H264_CABAC_MAX_MB_W] __attribute__((aligned(16)));
static pix_mb_bot_t ls_bot_out[2][H264_OUT_BATCH] __attribute__((aligned(16)));

static uint16_t ls_unfilt_y[H264_CABAC_MAX_MB_W * 16] __attribute__((aligned(128)));
static uint16_t ls_unfilt_cb[H264_CABAC_MAX_MB_W * 8] __attribute__((aligned(128)));
static uint16_t ls_unfilt_cr[H264_CABAC_MAX_MB_W * 8] __attribute__((aligned(128)));
static uint16_t ls_top_unf_y[H264_CABAC_MAX_MB_W * 16] __attribute__((aligned(128)));
static uint16_t ls_top_unf_cb[H264_CABAC_MAX_MB_W * 8] __attribute__((aligned(128)));
static uint16_t ls_top_unf_cr[H264_CABAC_MAX_MB_W * 8] __attribute__((aligned(128)));

/* Deblock scratch (16x16 MB at col 8 [16B-aligned] + 4 left cols at [4..7] + 4 top rows at [0..3]) */
static uint16_t ls_deb_y[20][32]  __attribute__((aligned(128)));
static uint16_t ls_deb_cb[12][24] __attribute__((aligned(128)));
static uint16_t ls_deb_cr[12][24] __attribute__((aligned(128)));
static uint16_t ls_deb_left_y[16][4]  __attribute__((aligned(16)));
static uint16_t ls_deb_left_cb[8][4]  __attribute__((aligned(16)));
static uint16_t ls_deb_left_cr[8][4]  __attribute__((aligned(16)));
static h264_out_mb_t ls_prev_mb __attribute__((aligned(128)));
static uint16_t ls_top4_put[2][H264_OUT_BATCH][4 * 16 + 4 * 8 + 4 * 8] __attribute__((aligned(16)));
static uint16_t ls_top4_get[2][4 * 16 + 4 * 8 + 4 * 8] __attribute__((aligned(16)));
static mfc_list_element_t ls_top4_get_lst[2][12] __attribute__((aligned(16)));
static mfc_list_element_t ls_top4_lst[2][H264_OUT_BATCH][16] __attribute__((aligned(16)));
static uint8_t  ls_out8_y[2][16 * H264_OUT_BATCH * 16] __attribute__((aligned(128)));
static uint8_t  ls_out8_cb[2][8 * H264_OUT_BATCH * 8]  __attribute__((aligned(128)));
static uint8_t  ls_out8_cr[2][8 * H264_OUT_BATCH * 8]  __attribute__((aligned(128)));
static uint8_t  ls_top4_put8[2][4 * 64 + 4 * 32 + 4 * 32] __attribute__((aligned(16)));
static uint8_t  ls_top4_get8[2][12][16] __attribute__((aligned(16)));

/* Outbound colocated MV / mb_type / ref_index batch buffers */
static int16_t  ls_col_mv[2][2][4][H264_OUT_BATCH * 4 * 2] __attribute__((aligned(16)));
static uint32_t ls_col_mbt[2][H264_OUT_BATCH][4] __attribute__((aligned(16)));
static uint32_t ls_col_ref[2][2][H264_OUT_BATCH][4] __attribute__((aligned(16)));

/* Precomputed base dequant tables (qp % 6 == 0..5) */
static uint32_t ls_dq4[6][6][16] __attribute__((aligned(16)));
static uint32_t ls_dq8[2][6][64] __attribute__((aligned(16)));

/* Record storage for current MB (up to 1024 int16_t = 2048 B) */
static int16_t ls_mb_rec[1024] __attribute__((aligned(16)));
static uint8_t ls_col_tmp[7][16] __attribute__((aligned(16)));
static uint8_t ls_abort_word[16] __attribute__((aligned(16)));

/* Tables (matching FFmpeg h264data.c / h264_loopfilter.c / h264_ps.c) */
static const uint8_t pix_deb_alpha[52] = {
  0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,4,4,5,6,7,8,9,10,12,13,
  15,17,20,22,25,28,32,36,40,45,50,56,63,71,80,90,101,113,127,144,162,182,203,226,255,255
};
static const uint8_t pix_deb_beta[52] = {
  0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,2,2,3,3,3,3,4,4,4,
  6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,15,16,16,17,17,18,18
};
static const uint8_t pix_deb_tc0[52][3] = {
  {0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},
  {0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,1},{0,0,1},{0,0,1},{0,0,1},{0,1,1},{0,1,1},{1,1,1},{1,1,1},{1,1,1},
  {1,1,1},{1,1,2},{1,1,2},{1,1,2},{1,1,2},{1,2,3},{1,2,3},{2,2,3},{2,2,4},{2,3,4},{2,3,4},{3,3,5},{3,4,6},
  {3,4,6},{4,5,7},{4,5,8},{4,6,9},{5,7,10},{6,8,11},{6,8,13},{7,10,14},{8,11,16},{9,12,18},{10,13,20},
  {11,15,23},{13,17,25}
};
static const uint8_t pix_zz4[16] = { 0,1,4,8,5,2,3,6,9,12,13,10,7,11,14,15 };
static const uint8_t pix_zz8[64] = {
  0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,
  35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63
};
static const uint8_t pix_dq4_init[6][3] = {
  {10,13,16},{11,14,18},{13,16,20},{14,18,23},{16,20,25},{18,23,29}
};
static const uint8_t pix_dq8_init[6][6] = {
  {20,18,32,19,25,24},{22,19,35,21,28,26},{26,23,42,24,33,31},
  {28,25,45,26,35,33},{32,28,51,30,40,38},{36,32,58,34,46,43}
};
static const uint8_t pix_dq8_scan[16] = { 0,3,4,3,3,1,5,1,4,5,2,5,3,1,5,1 };
/* Fast div6 / rem6 for qp 0..63 */
static const uint8_t pix_div6[64] = {
  0,0,0,0,0,0,1,1,1,1,1,1,2,2,2,2,2,2,3,3,3,3,3,3,4,4,4,4,4,4,5,5,5,5,5,5,
  6,6,6,6,6,6,7,7,7,7,7,7,8,8,8,8,8,8,9,9,9,9,9,9,10,10,10,10
};
static const uint8_t pix_rem6[64] = {
  0,1,2,3,4,5,0,1,2,3,4,5,0,1,2,3,4,5,0,1,2,3,4,5,0,1,2,3,4,5,0,1,2,3,4,5,
  0,1,2,3,4,5,0,1,2,3,4,5,0,1,2,3,4,5,0,1,2,3,4,5,0,1,2,3
};

static const uint8_t pix_b_shape[22] = { 0,0,0,0, 1,2,1,2,1,2,1,2,1,2,1,2,1,2,1,2,1,2 };
static const uint8_t pix_b_pred[22][2] = {
  {0,0},{1,0},{2,0},{3,0}, {1,1},{1,1},{2,2},{2,2},{1,2},{1,2},
  {2,1},{2,1},{1,3},{1,3},{2,3},{2,3},{3,1},{3,1},{3,2},{3,2},{3,3},{3,3}
};
static const uint8_t pix_bsub_pred[13]  = { 0,1,2,3, 1,1,2,2,3,3, 1,2,3 };
static const uint8_t pix_bsub_shape[13] = { 0,0,0,0, 1,2,1,2,1,2, 3,3,3 };
static const uint8_t pix_shape_n[4]     = { 1,2,2,4 };
static const uint8_t pix_sub_part[4][4][4] = {
  { {0,0,2,2} },
  { {0,0,2,1},{0,1,2,1} },
  { {0,0,1,2},{1,0,1,2} },
  { {0,0,1,1},{1,0,1,1},{0,1,1,1},{1,1,1,1} },
};

static const uint32_t pix_p_mbt[4] = {
  FF_MB_TYPE_16x16 | FF_MB_TYPE_P0L0,
  FF_MB_TYPE_16x8  | FF_MB_TYPE_P0L0 | FF_MB_TYPE_P1L0,
  FF_MB_TYPE_8x16  | FF_MB_TYPE_P0L0 | FF_MB_TYPE_P1L0,
  FF_MB_TYPE_8x8   | FF_MB_TYPE_P0L0 | FF_MB_TYPE_P1L0,
};
static const uint32_t pix_b_mbt[23] = {
  FF_MB_TYPE_DIRECT2 | FF_MB_TYPE_L0L1,
  FF_MB_TYPE_16x16 | FF_MB_TYPE_P0L0,
  FF_MB_TYPE_16x16 | FF_MB_TYPE_P0L1,
  FF_MB_TYPE_16x16 | FF_MB_TYPE_P0L0 | FF_MB_TYPE_P0L1,
  FF_MB_TYPE_16x8  | FF_MB_TYPE_P0L0 | FF_MB_TYPE_P1L0,
  FF_MB_TYPE_8x16  | FF_MB_TYPE_P0L0 | FF_MB_TYPE_P1L0,
  FF_MB_TYPE_16x8  | FF_MB_TYPE_P0L1 | FF_MB_TYPE_P1L1,
  FF_MB_TYPE_8x16  | FF_MB_TYPE_P0L1 | FF_MB_TYPE_P1L1,
  FF_MB_TYPE_16x8  | FF_MB_TYPE_P0L0 | FF_MB_TYPE_P1L1,
  FF_MB_TYPE_8x16  | FF_MB_TYPE_P0L0 | FF_MB_TYPE_P1L1,
  FF_MB_TYPE_16x8  | FF_MB_TYPE_P0L1 | FF_MB_TYPE_P1L0,
  FF_MB_TYPE_8x16  | FF_MB_TYPE_P0L1 | FF_MB_TYPE_P1L0,
  FF_MB_TYPE_16x8  | FF_MB_TYPE_P0L0 | FF_MB_TYPE_P1L0 | FF_MB_TYPE_P1L1,
  FF_MB_TYPE_8x16  | FF_MB_TYPE_P0L0 | FF_MB_TYPE_P1L0 | FF_MB_TYPE_P1L1,
  FF_MB_TYPE_16x8  | FF_MB_TYPE_P0L1 | FF_MB_TYPE_P1L0 | FF_MB_TYPE_P1L1,
  FF_MB_TYPE_8x16  | FF_MB_TYPE_P0L1 | FF_MB_TYPE_P1L0 | FF_MB_TYPE_P1L1,
  FF_MB_TYPE_16x8  | FF_MB_TYPE_P0L0 | FF_MB_TYPE_P0L1 | FF_MB_TYPE_P1L0,
  FF_MB_TYPE_8x16  | FF_MB_TYPE_P0L0 | FF_MB_TYPE_P0L1 | FF_MB_TYPE_P1L0,
  FF_MB_TYPE_16x8  | FF_MB_TYPE_P0L0 | FF_MB_TYPE_P0L1 | FF_MB_TYPE_P1L1,
  FF_MB_TYPE_8x16  | FF_MB_TYPE_P0L0 | FF_MB_TYPE_P0L1 | FF_MB_TYPE_P1L1,
  FF_MB_TYPE_16x8  | FF_MB_TYPE_L0L1,
  FF_MB_TYPE_8x16  | FF_MB_TYPE_L0L1,
  FF_MB_TYPE_8x8   | FF_MB_TYPE_L0L1,
};

static inline int pix_abs(int x) { return x < 0 ? -x : x; }
static inline int pix_blk_zidx(int x, int y) { return 4 * (2 * (y >> 1) + (x >> 1)) + 2 * (y & 1) + (x & 1); }
static inline int pix_med3(int a, int b, int c)
{
  int mx = a > b ? a : b, mn = a < b ? a : b;
  return c > mx ? mx : (c < mn ? mn : c);
}

static void pix_signal_abort(uint64_t ctrl_ea)
{
  if (!ctrl_ea)
    return;
  uint64_t ea = ctrl_ea + 128u + 4u;
  uint32_t *w = (uint32_t *)(void *)(ls_abort_word + (ea & 15u));
  *w = 1u;
  mfc_put(w, ea, 4u, PIX_TAG_META, 0, 0);
  spu_dma_wait(PIX_TAG_META);
}

static void pix_init_dequant(void)
{
  for (int i = 0; i < 6; i++) {
    for (int q = 0; q < 6; q++) {
      for (int x = 0; x < 16; x++) {
        int dst = (x >> 2) | ((x << 2) & 0xF);
        int cls = (x & 1) + ((x >> 2) & 1);
        ls_dq4[i][q][dst] = ((uint32_t)pix_dq4_init[q][cls] * (uint32_t)ls_phdr.scaling_matrix4[i][x]) << 2;
      }
    }
  }
  for (int c = 0; c < 2; c++) {
    for (int q = 0; q < 6; q++) {
      for (int x = 0; x < 64; x++) {
        int dst = (x >> 3) | ((x & 7) << 3);
        int cls = pix_dq8_scan[((x >> 1) & 12) | (x & 3)];
        ls_dq8[c][q][dst] = (uint32_t)pix_dq8_init[q][cls] * (uint32_t)ls_phdr.scaling_matrix8[c][x];
      }
    }
  }
}

/* Ring reader over 2 MB power-of-2 ring */
typedef struct pix_ring_rd {
  uint64_t ring_ea;
  uint32_t ring_mask;
  uint32_t total;
  uint32_t base_off;
  uint32_t loaded_off[2];
  uint32_t loaded_len[2];
  uint32_t cur_slot;
  uint32_t cur_pos;
  uint8_t  inflight[2];
} pix_ring_rd_t;

static void prr_start_load(pix_ring_rd_t *rr, uint32_t slot, uint32_t off)
{
  if (off >= rr->total) {
    rr->inflight[slot] = 0;
    rr->loaded_len[slot] = 0;
    return;
  }
  uint32_t al_off = off & ~15u;
  uint32_t ring_off = (rr->base_off + al_off) & rr->ring_mask;
  uint32_t rem = rr->total - al_off;
  uint32_t to_wrap = (rr->ring_mask + 1u) - ring_off;
  if (rem > H264_REC_CHUNK) rem = H264_REC_CHUNK;
  if (rem > to_wrap) rem = to_wrap;
  uint32_t sz = (rem + 15u) & ~15u;
  if (sz > to_wrap) sz = to_wrap;
  if (sz > H264_REC_CHUNK) sz = H264_REC_CHUNK;
  mfc_get(h264_spu_rec_buf[slot], rr->ring_ea + ring_off, sz, slot ? TAG_REC1 : TAG_REC0, 0, 0);
  rr->loaded_off[slot] = al_off;
  rr->loaded_len[slot] = rem;
  rr->inflight[slot]   = 1;
}

static void prr_init(pix_ring_rd_t *rr, uint64_t ring_ea, uint32_t ring_bytes,
                     uint32_t row_off, uint32_t row_bytes)
{
  uint32_t al_base = row_off & 15u;
  rr->ring_ea   = ring_ea;
  rr->ring_mask = ring_bytes - 1u;
  rr->base_off  = row_off - al_base;
  rr->total     = al_base + row_bytes;
  rr->cur_slot  = 0;
  rr->cur_pos   = al_base;
  rr->inflight[0] = rr->inflight[1] = 0;
  rr->loaded_off[0] = rr->loaded_off[1] = 0;
  rr->loaded_len[0] = rr->loaded_len[1] = 0;
  prr_start_load(rr, 0, 0);
  if (rr->loaded_len[0] < rr->total)
    prr_start_load(rr, 1, rr->loaded_off[0] + rr->loaded_len[0]);
}

static void prr_read(pix_ring_rd_t *rr, void *dst, uint32_t n)
{
  uint8_t *out = (uint8_t *)dst;
  while (n > 0) {
    uint32_t s = rr->cur_slot;
    uint32_t end = rr->loaded_off[s] + rr->loaded_len[s];
    if (rr->cur_pos >= end) {
      uint32_t next_s = s ^ 1u;
      if (!rr->inflight[next_s] && rr->loaded_off[next_s] + rr->loaded_len[next_s] <= rr->cur_pos)
        prr_start_load(rr, next_s, rr->cur_pos);
      rr->cur_slot = next_s;
      s = next_s;
    }
    if (rr->inflight[s]) {
      spu_dma_wait(s ? TAG_REC1 : TAG_REC0);
      rr->inflight[s] = 0;
      uint32_t next_off = rr->loaded_off[s] + rr->loaded_len[s];
      if (next_off < rr->total && !rr->inflight[s ^ 1u] &&
          rr->loaded_off[s ^ 1u] + rr->loaded_len[s ^ 1u] <= next_off)
        prr_start_load(rr, s ^ 1u, next_off);
    }
    uint32_t rel = rr->cur_pos - rr->loaded_off[s];
    uint32_t avail = rr->loaded_len[s] - rel;
    uint32_t take = (n < avail) ? n : avail;
    memcpy(out, h264_spu_rec_buf[s] + rel, take);
    out += take;
    rr->cur_pos += take;
    n -= take;
  }
}

static void prr_finish(pix_ring_rd_t *rr)
{
  if (rr->inflight[0]) spu_dma_wait(TAG_REC0);
  if (rr->inflight[1]) spu_dma_wait(TAG_REC1);
}

static int pix_wait_cabac_row(int mb_y, h264_cabac_row_entry_t *out)
{
  uint64_t ea = ls_phdr.row_tab_ea + (uint64_t)mb_y * sizeof(h264_cabac_row_entry_t);
  for (;;) {
    spu_dma_get_sync(&ls_crt, ea, 16u, PIX_TAG_CABAC_RT);
    if (ls_crt.done) {
      *out = ls_crt;
      return (ls_crt.done == 1u) ? 0 : (int)(ls_crt.err ? ls_crt.err : H264_CABAC_ERR_OVERRUN);
    }
    uint32_t s = (uint32_t)spu_readch(SPU_RdDec);
    while ((s - (uint32_t)spu_readch(SPU_RdDec)) < 120u)
      ;
  }
}

static inline uint32_t pix_dma_get_u32(uint64_t ea)
{
  uint32_t al = (uint32_t)(ea & 15u);
  mfc_get(ls_col_tmp[0], ea - al, 16u, PIX_TAG_COL, 0, 0);
  spu_dma_wait(PIX_TAG_COL);
  uint32_t v;
  memcpy(&v, ls_col_tmp[0] + al, 4u);
  return v;
}

static uint32_t pix_wait_row_ready(int prev_row, uint32_t need, uint32_t mb_w)
{
  uint64_t ea = ls_phdr.row_prog_ea + (uint64_t)prev_row * 128u;
  for (;;) {
    spu_dma_get_sync(ls_prog_rd, ea, 32u, TAG_PROG);
    uint32_t p0 = ls_prog_rd[0];
    uint32_t p1 = ls_prog_rd[4];
    uint32_t ready;
    if (p0 >= mb_w && p1 >= mb_w)
      ready = mb_w;
    else if (p0 == 0u)
      ready = 0u;
    else if (p1 == 0u)
      ready = (p0 < 4u) ? p0 : 4u;
    else if (p0 > p1)
      ready = (p0 < p1 + 4u) ? p0 : (p1 + 4u);
    else
      ready = (p1 < p0 + 4u) ? p1 : (p0 + 4u);
    if (ready >= need)
      return (ready > mb_w) ? mb_w : ready;
    uint32_t s = (uint32_t)spu_readch(SPU_RdDec);
    while ((s - (uint32_t)spu_readch(SPU_RdDec)) < 80u)
      ;
  }
}

static void pix_start_top4_get(int mb_x, int mb_y, int slot, uint32_t tag)
{
  if (g_bd_shift == 0) {
    uint64_t ty_ea  = ls_phdr.cur_data_ea[0] + (int64_t)(mb_y * 16 - 4) * ls_phdr.cur_ls[0] + (uint32_t)(mb_x * 16);
    uint64_t cb_al  = ls_phdr.cur_data_ea[1] + (int64_t)(mb_y * 8 - 4)  * ls_phdr.cur_ls[1] + (uint32_t)((mb_x & ~1) * 8);
    uint64_t cr_al  = ls_phdr.cur_data_ea[2] + (int64_t)(mb_y * 8 - 4)  * ls_phdr.cur_ls[1] + (uint32_t)((mb_x & ~1) * 8);
    for (int r = 0; r < 4; r++) {
      mfc_get(ls_top4_get8[slot][r],     ty_ea + (int64_t)r * ls_phdr.cur_ls[0], 16u, tag, 0, 0);
      mfc_get(ls_top4_get8[slot][4 + r], cb_al + (int64_t)r * ls_phdr.cur_ls[1], 16u, tag, 0, 0);
      mfc_get(ls_top4_get8[slot][8 + r], cr_al + (int64_t)r * ls_phdr.cur_ls[1], 16u, tag, 0, 0);
    }
    return;
  }
  uint64_t ty_ea  = ls_phdr.cur_data_ea[0] + (int64_t)(mb_y * 16 - 4) * ls_phdr.cur_ls[0] + (uint32_t)(mb_x * 32);
  uint64_t tcb_ea = ls_phdr.cur_data_ea[1] + (int64_t)(mb_y * 8 - 4)  * ls_phdr.cur_ls[1] + (uint32_t)(mb_x * 16);
  uint64_t tcr_ea = ls_phdr.cur_data_ea[2] + (int64_t)(mb_y * 8 - 4)  * ls_phdr.cur_ls[1] + (uint32_t)(mb_x * 16);
  mfc_list_element_t *tl = ls_top4_get_lst[slot];
  for (int r = 0; r < 4; r++) {
    tl[r].notify = 0; tl[r].size = 32u;
    tl[r].eal = (uint32_t)(ty_ea + (int64_t)r * ls_phdr.cur_ls[0]);
    tl[4 + r].notify = 0; tl[4 + r].size = 16u;
    tl[4 + r].eal = (uint32_t)(tcb_ea + (int64_t)r * ls_phdr.cur_ls[1]);
    tl[8 + r].notify = 0; tl[8 + r].size = 16u;
    tl[8 + r].eal = (uint32_t)(tcr_ea + (int64_t)r * ls_phdr.cur_ls[1]);
  }
  mfc_getl(ls_top4_get[slot], ty_ea, tl, 12u * sizeof(mfc_list_element_t), tag, 0, 0);
}

static void pix_load_col_mb(int mb_x, int mb_y, pix_col_mb_t *col)
{
  int mb_xy = mb_x + mb_y * ls_phdr.col_mb_stride;
  int bs = ls_phdr.col_b_stride;
  uint64_t mbt_ea  = ls_phdr.col_mb_type_ea + (uint64_t)mb_xy * 4u;
  uint64_t ref0_ea = ls_phdr.col_ref_ea[0]  + (uint64_t)mb_xy * 4u;
  uint64_t ref1_ea = ls_phdr.col_ref_ea[1]  + (uint64_t)mb_xy * 4u;
  uint32_t mbt_al  = (uint32_t)(mbt_ea & 15u);
  uint32_t ref0_al = (uint32_t)(ref0_ea & 15u);
  uint32_t ref1_al = (uint32_t)(ref1_ea & 15u);

  if (((ls_phdr.col_mv_ea[0] | ls_phdr.col_mv_ea[1]) & 15u) == 0u && ((bs & 3) == 0)) {
    mfc_get(ls_col_tmp[0], mbt_ea  - mbt_al,  16u, PIX_TAG_COL, 0, 0);
    mfc_get(ls_col_tmp[1], ref0_ea - ref0_al, 16u, PIX_TAG_COL, 0, 0);
    mfc_get(ls_col_tmp[2], ref1_ea - ref1_al, 16u, PIX_TAG_COL, 0, 0);
    for (int l = 0; l < 2; l++) {
      uint64_t r0_ea = ls_phdr.col_mv_ea[l] + (uint64_t)((mb_y * 4 + 0) * bs + mb_x * 4) * 4u;
      uint64_t r3_ea = ls_phdr.col_mv_ea[l] + (uint64_t)((mb_y * 4 + 3) * bs + mb_x * 4) * 4u;
      mfc_get(ls_col_tmp[3 + l * 2], r0_ea, 16u, PIX_TAG_COL, 0, 0);
      mfc_get(ls_col_tmp[4 + l * 2], r3_ea, 16u, PIX_TAG_COL, 0, 0);
    }
    spu_dma_wait(PIX_TAG_COL);
    memcpy(&col->mb_type, ls_col_tmp[0] + mbt_al, 4u);
    memcpy(col->ref[0],   ls_col_tmp[1] + ref0_al, 4u);
    memcpy(col->ref[1],   ls_col_tmp[2] + ref1_al, 4u);
    for (int l = 0; l < 2; l++) {
      memcpy(col->mv[l][0], ls_col_tmp[3 + l * 2] + 0,  4u);
      memcpy(col->mv[l][1], ls_col_tmp[3 + l * 2] + 12, 4u);
      memcpy(col->mv[l][2], ls_col_tmp[4 + l * 2] + 0,  4u);
      memcpy(col->mv[l][3], ls_col_tmp[4 + l * 2] + 12, 4u);
    }
    return;
  }

  col->mb_type = pix_dma_get_u32(mbt_ea);
  for (int l = 0; l < 2; l++) {
    uint32_t r = pix_dma_get_u32(ls_phdr.col_ref_ea[l] + (uint64_t)mb_xy * 4u);
    memcpy(col->ref[l], &r, 4u);
  }
  static const uint8_t cx[4] = { 0, 3, 0, 3 };
  static const uint8_t cy[4] = { 0, 0, 3, 3 };
  for (int l = 0; l < 2; l++) {
    for (int b8 = 0; b8 < 4; b8++) {
      int idx = (mb_x * 4 + cx[b8]) + (mb_y * 4 + cy[b8]) * bs;
      uint32_t mv = pix_dma_get_u32(ls_phdr.col_mv_ea[l] + (uint64_t)idx * 4u);
      memcpy(col->mv[l][b8], &mv, 4u);
    }
  }
}

/* Neighbor lookup (left/top/top-right/top-left/current) */
static void pix_clear_motion(pix_mbinfo_t *m)
{
  vec_int4 *q = (vec_int4 *)(void *)m->mv;
  for (int k = 0; k < 8; k++) q[k] = spu_splats(0);
  for (int k = 8; k < 14; k++) q[k] = spu_splats(-1);
}

static void pix_set_motion(pix_mbinfo_t *m, int list, int x, int y, int w, int h, int ref, int mx, int my)
{
  int16_t id = (ref >= 0) ? ls_phdr.ref_id[list][ref] : -1;
  int16_t mvx = (ref >= 0) ? (int16_t)mx : 0;
  int16_t mvy = (ref >= 0) ? (int16_t)my : 0;
  for (int j = y; j < y + h; j++) {
    for (int i = x; i < x + w; i++) {
      int bi = j * 4 + i;
      m->ref[list][bi]   = (int8_t)ref;
      m->mv[list][bi][0] = mvx;
      m->mv[list][bi][1] = mvy;
      m->refid[list][bi] = id;
    }
  }
}

static int pix_nb_get(int mb_x, int mb_y, int mb_w, int x, int y, int first,
                      int list, int *out_ref, int *out_mv)
{
  int availL = (mb_x > 0), availT = (mb_y > 0);
  int availTR = (mb_y > 0 && mb_x + 1 < mb_w), availTL = (mb_y > 0 && mb_x > 0);
  if (y < 0) {
    if (x < 0) {
      if (!availTL) return 0;
      const pix_mb_bot_t *t = &ls_top_nb[mb_x - 1];
      *out_ref = t->ref[list][3];
      out_mv[0] = (*out_ref < 0) ? 0 : t->mv[list][3][0];
      out_mv[1] = (*out_ref < 0) ? 0 : t->mv[list][3][1];
    } else if (x >= 4) {
      if (!availTR) return 0;
      const pix_mb_bot_t *t = &ls_top_nb[mb_x + 1];
      *out_ref = t->ref[list][0];
      out_mv[0] = (*out_ref < 0) ? 0 : t->mv[list][0][0];
      out_mv[1] = (*out_ref < 0) ? 0 : t->mv[list][0][1];
    } else {
      if (!availT) return 0;
      const pix_mb_bot_t *t = &ls_top_nb[mb_x];
      *out_ref = t->ref[list][x];
      out_mv[0] = (*out_ref < 0) ? 0 : t->mv[list][x][0];
      out_mv[1] = (*out_ref < 0) ? 0 : t->mv[list][x][1];
    }
    return 1;
  }
  if (x < 0) {
    if (!availL) return 0;
    int bi = y * 4 + 3;
    *out_ref = ls_mbi_left.ref[list][bi];
    out_mv[0] = (*out_ref < 0) ? 0 : ls_mbi_left.mv[list][bi][0];
    out_mv[1] = (*out_ref < 0) ? 0 : ls_mbi_left.mv[list][bi][1];
    return 1;
  }
  if (x >= 4 || pix_blk_zidx(x, y) >= first)
    return 0;
  int bi = y * 4 + x;
  *out_ref = ls_mbi_cur.ref[list][bi];
  out_mv[0] = (*out_ref < 0) ? 0 : ls_mbi_cur.mv[list][bi][0];
  out_mv[1] = (*out_ref < 0) ? 0 : ls_mbi_cur.mv[list][bi][1];
  return 1;
}

static void pix_neighbours(int mb_x, int mb_y, int mb_w, int list, int x, int y, int w, int first,
                           int r[3], int mv[3][2])
{
  static const int dx[3] = { -1, 0, 0 }, dy[3] = { 0, -1, -1 };
  for (int n = 0; n < 3; n++) {
    int nx = (n == 2) ? (x + w) : (x + dx[n]);
    int ny = y + dy[n];
    int ok = pix_nb_get(mb_x, mb_y, mb_w, nx, ny, first, list, &r[n], mv[n]);
    if (n == 2 && !ok)
      ok = pix_nb_get(mb_x, mb_y, mb_w, x - 1, y - 1, first, list, &r[n], mv[n]);
    if (!ok) {
      r[n] = -2;
      mv[n][0] = mv[n][1] = 0;
    }
  }
}

static void pix_pred_from(const int r[3], const int mv[3][2], int ref, int shape, int *mx, int *my)
{
  if (shape == 1 && r[1] == ref) { *mx = mv[1][0]; *my = mv[1][1]; return; }
  if (shape == 2 && r[0] == ref) { *mx = mv[0][0]; *my = mv[0][1]; return; }
  if (shape == 3 && r[0] == ref) { *mx = mv[0][0]; *my = mv[0][1]; return; }
  if (shape == 4 && r[2] == ref) { *mx = mv[2][0]; *my = mv[2][1]; return; }
  int match = (r[0] == ref) + (r[1] == ref) + (r[2] == ref);
  if (match == 1) {
    int k = (r[0] == ref) ? 0 : (r[1] == ref ? 1 : 2);
    *mx = mv[k][0]; *my = mv[k][1];
  } else if (match == 0 && r[1] == -2 && r[2] == -2 && r[0] != -2) {
    *mx = mv[0][0]; *my = mv[0][1];
  } else {
    *mx = pix_med3(mv[0][0], mv[1][0], mv[2][0]);
    *my = pix_med3(mv[0][1], mv[1][1], mv[2][1]);
  }
}

static void pix_pred_mv(int mb_x, int mb_y, int mb_w, int list, int ref,
                        int x, int y, int w, int shape, int *mx, int *my)
{
  int r[3], mv[3][2];
  pix_neighbours(mb_x, mb_y, mb_w, list, x, y, w, pix_blk_zidx(x, y), r, mv);
  pix_pred_from(r, mv, ref, shape, mx, my);
}

static inline int pix_min_pos(int a, int b)
{
  return (a >= 0 && b >= 0) ? (a < b ? a : b) : (a > b ? a : b);
}

static void pix_direct_spatial(int mb_x, int mb_y, int mb_w, int mask)
{
  int r[2][3], mv[2][3][2], ref[2], mvp[2][2], zero = 0;
  for (int l = 0; l < 2; l++) {
    pix_neighbours(mb_x, mb_y, mb_w, l, 0, 0, 4, 0, r[l], mv[l]);
    ref[l] = pix_min_pos(r[l][0] < 0 ? -1 : r[l][0],
                         pix_min_pos(r[l][1] < 0 ? -1 : r[l][1], r[l][2] < 0 ? -1 : r[l][2]));
  }
  if (ref[0] < 0 && ref[1] < 0) {
    ref[0] = ref[1] = 0;
    zero = 1;
  }
  for (int l = 0; l < 2; l++) {
    mvp[l][0] = mvp[l][1] = 0;
    if (!zero && ref[l] >= 0)
      pix_pred_from(r[l], (const int (*)[2])mv[l], ref[l], 0, &mvp[l][0], &mvp[l][1]);
  }
  if (!zero && (ref[0] == 0 || ref[1] == 0) &&
      (mvp[0][0] | mvp[0][1] | mvp[1][0] | mvp[1][1]) != 0 &&
      !ls_phdr.col_long_term) {
    pix_col_mb_t col;
    pix_load_col_mb(mb_x, mb_y, &col);
    int col_intra = (col.mb_type & (FF_MB_TYPE_INTRA4x4 | FF_MB_TYPE_INTRA16x16 | FF_MB_TYPE_INTRA_PCM)) != 0;
    int col_16x16 = (col.mb_type & FF_MB_TYPE_16x16) != 0;
    for (int b8 = 0; b8 < 4; b8++) {
      if (!(mask & (1 << b8))) continue;
      int x = (b8 & 1) * 2, y = (b8 >> 1) * 2;
      int cz = 0;
      if (!col_intra) {
        int cb = col_16x16 ? 0 : b8;
        int cr0 = col.ref[0][cb], cr1 = col.ref[1][cb];
        if (cr0 == 0 && pix_abs(col.mv[0][cb][0]) <= 1 && pix_abs(col.mv[0][cb][1]) <= 1)
          cz = 1;
        else if (cr0 < 0 && cr1 == 0 && ls_phdr.x264_build_gt33 &&
                 pix_abs(col.mv[1][cb][0]) <= 1 && pix_abs(col.mv[1][cb][1]) <= 1)
          cz = 1;
      }
      for (int l = 0; l < 2; l++) {
        if (ref[l] < 0)
          pix_set_motion(&ls_mbi_cur, l, x, y, 2, 2, -1, 0, 0);
        else if (ref[l] == 0 && cz)
          pix_set_motion(&ls_mbi_cur, l, x, y, 2, 2, 0, 0, 0);
        else
          pix_set_motion(&ls_mbi_cur, l, x, y, 2, 2, ref[l], mvp[l][0], mvp[l][1]);
      }
    }
    return;
  }
  for (int b8 = 0; b8 < 4; b8++) {
    if (!(mask & (1 << b8))) continue;
    int x = (b8 & 1) * 2, y = (b8 >> 1) * 2;
    for (int l = 0; l < 2; l++) {
      if (ref[l] < 0)
        pix_set_motion(&ls_mbi_cur, l, x, y, 2, 2, -1, 0, 0);
      else if (zero)
        pix_set_motion(&ls_mbi_cur, l, x, y, 2, 2, ref[l], 0, 0);
      else
        pix_set_motion(&ls_mbi_cur, l, x, y, 2, 2, ref[l], mvp[l][0], mvp[l][1]);
    }
  }
}

static int pix_direct_temporal(int mb_x, int mb_y, int mask)
{
  pix_col_mb_t col;
  pix_load_col_mb(mb_x, mb_y, &col);
  int col_intra = (col.mb_type & (FF_MB_TYPE_INTRA4x4 | FF_MB_TYPE_INTRA16x16 | FF_MB_TYPE_INTRA_PCM)) != 0;
  int col_16x16 = (col.mb_type & FF_MB_TYPE_16x16) != 0;
  for (int b8 = 0; b8 < 4; b8++) {
    if (!(mask & (1 << b8))) continue;
    int x = (b8 & 1) * 2, y = (b8 >> 1) * 2;
    if (col_intra) {
      pix_set_motion(&ls_mbi_cur, 0, x, y, 2, 2, 0, 0, 0);
      pix_set_motion(&ls_mbi_cur, 1, x, y, 2, 2, 0, 0, 0);
      continue;
    }
    int cb = col_16x16 ? 0 : b8;
    int l = (col.ref[0][cb] >= 0) ? 0 : 1;
    int rcol = col.ref[l][cb];
    int ref0 = (rcol >= 0 && rcol < H264_PIX_MAX_REFS) ? ls_phdr.map_col_to_list0[l][rcol] : 0;
    if (ref0 < 0 || ref0 >= ls_phdr.num_ref[0])
      return -1;
    int mvx = col.mv[l][cb][0], mvy = col.mv[l][cb][1];
    int scale = ls_phdr.dist_scale_factor[ref0];
    int m0x = (scale * mvx + 128) >> 8;
    int m0y = (scale * mvy + 128) >> 8;
    pix_set_motion(&ls_mbi_cur, 0, x, y, 2, 2, ref0, m0x, m0y);
    pix_set_motion(&ls_mbi_cur, 1, x, y, 2, 2, 0, m0x - mvx, m0y - mvy);
  }
  return 0;
}

static int pix_walk_record(const int16_t *h, pix_blocks_t *b)
{
  const int16_t *w = h + H264_MBH_SIZE;
  int type = h[H264_MBH_TYPE];
  int cbp  = h[H264_MBH_CBP];
  int t8   = h[H264_MBH_FLAGS] & H264_MBF_OUT_T8;
  uint16_t cl = (uint16_t)h[H264_MBH_CBF_LUMA];
  uint16_t cc = (uint16_t)h[H264_MBH_CBF_CHROMA];
  memset(b, 0, sizeof(*b));
  if (type == H264_MBT_SKIP)
    return 0;
  if (h[H264_MBH_FLAGS] & H264_MBF_OUT_PCM) {
    b->pcm = w;
    return 0;
  }
  if (type < 100) {
    b->mvd = w;
    w += (2 * h[H264_MBH_NMVD] + 7) & ~7;
  }
  if (type >= 101 && type <= 124 && (cc & 1u)) {
    b->lumadc = w;
    w += 16;
  }
  for (int b8 = 0; b8 < 4; b8++) {
    if (!((cbp >> b8) & 1)) continue;
    if (t8) {
      b->luma8[b8] = w;
      w += 64;
      continue;
    }
    int bx = (b8 & 1) * 2, by = (b8 >> 1) * 2;
    for (int i = 0; i < 4; i++) {
      int x = bx + (i & 1), y = by + (i >> 1);
      if ((cl >> (y * 4 + x)) & 1u) {
        b->luma4[b8 * 4 + i] = w;
        w += 16;
      }
    }
  }
  if (cbp >> 4) {
    for (int c = 0; c < 2; c++) {
      if ((cc >> (1 + c)) & 1u) {
        b->cdc[c] = w;
        w += 8;
      }
    }
  }
  if ((cbp >> 4) == 2) {
    for (int c = 0; c < 2; c++) {
      for (int i = 0; i < 4; i++) {
        if ((cc >> (3 + c * 4 + i)) & 1u) {
          b->cac[c][i] = w;
          w += 16;
        }
      }
    }
  }
  return ((int)(w - h) == h[H264_MBH_LEN]) ? 0 : -1;
}

static int pix_pred_imode(int mb_x, int mb_y, int x, int y)
{
  int a, b;
  if (x > 0) a = ls_mbi_cur.ipred[y * 4 + x - 1];
  else if (mb_x == 0) return 2;
  else a = ls_mbi_left.ipred[y * 4 + 3];
  if (y > 0) b = ls_mbi_cur.ipred[(y - 1) * 4 + x];
  else if (mb_y == 0) return 2;
  else b = ls_top_nb[mb_x].ipred[x];
  if (a < 0) a = 2;
  if (b < 0) b = 2;
  return (a < b) ? a : b;
}

static inline int pix_remap_i4_mode(int mode, int bx, int by, int availT, int availL)
{
  if (mode == 2) {
    int t = (by > 0) || availT;
    int l = (bx > 0) || availL;
    if (t && l) return 2;
    if (l) return 9;
    if (t) return 10;
    return 11;
  }
  return mode;
}

static inline int pix_remap_i16_mode(int spec_mode, int availT, int availL)
{
  /* I_16x16 Table 7-12: 0=VERT,1=HOR,2=DC,3=PLANE -> FFmpeg: 0=DC,1=HOR,2=VERT,3=PLANE,4=L_DC,5=T_DC,6=DC128 */
  int m = (spec_mode == 0) ? 2 : (spec_mode == 2 ? 0 : spec_mode);
  if (m == 0) {
    if (!availT && !availL) return 6;
    if (!availT) return 4;
    if (!availL) return 5;
  }
  return m;
}

static inline int pix_remap_c_mode(int spec_mode, int availT, int availL)
{
  /* Chroma Table 7-13: 0=DC,1=HOR,2=VERT,3=PLANE already matches FFmpeg */
  if (spec_mode == 0) {
    if (!availT && !availL) return 6;
    if (!availT) return 4;
    if (!availL) return 5;
  }
  return spec_mode;
}

/* 10-bit dequant + IDCT helpers matching FFmpeg h264_ps.c & h264idct_template.c */
static void pix_luma_dc_raster(int32_t out_dc[16], const int16_t *scan, int qp)
{
  /* Standard H.264 8.5.10: scan[i] -> c[zigzag4[i]], 2D Hadamard, scale by qmul0/256 */
  int32_t c[16], t[16];
  int32_t qmul0 = (int32_t)(ls_dq4[0][pix_rem6[qp]][0] << pix_div6[qp]);
  for (int i = 0; i < 16; i++)
    c[pix_zz4[i]] = scan[i];
  for (int i = 0; i < 4; i++) {
    int a = c[i*4+0], b = c[i*4+1], cc = c[i*4+2], d = c[i*4+3];
    t[i*4+0] = a + b + cc + d;
    t[i*4+1] = a + b - cc - d;
    t[i*4+2] = a - b - cc + d;
    t[i*4+3] = a - b + cc - d;
  }
  for (int k = 0; k < 4; k++) {
    int a = t[k], b = t[4+k], cc = t[8+k], d = t[12+k];
    out_dc[0  + k] = (int)((a + b + cc + d) * qmul0 + 128) >> 8;
    out_dc[4  + k] = (int)((a + b - cc - d) * qmul0 + 128) >> 8;
    out_dc[8  + k] = (int)((a - b - cc + d) * qmul0 + 128) >> 8;
    out_dc[12 + k] = (int)((a - b + cc - d) * qmul0 + 128) >> 8;
  }
}

static void pix_chroma_dc_10(int32_t dc[4], const int16_t *c, int comp, int is_intra, int qpc)
{
  int cqm = comp + 1 + (is_intra ? 0 : 3);
  int32_t qmul0 = (int32_t)(ls_dq4[cqm][pix_rem6[qpc]][0] << pix_div6[qpc]);
  int a = c[0] + c[1];
  int e = c[0] - c[1];
  int b = c[2] - c[3];
  int cc = c[2] + c[3];
  dc[0] = (int)((a + cc) * qmul0) >> 7;
  dc[1] = (int)((e + b)  * qmul0) >> 7;
  dc[2] = (int)((a - cc) * qmul0) >> 7;
  dc[3] = (int)((e - b)  * qmul0) >> 7;
}

static void pix_resid4_add(uint16_t *dst, int stride, const int16_t *scan,
                           int cqm, int qp, int has_dc, int32_t dc)
{
  int32_t d[16];
  memset(d, 0, sizeof(d));
  if (scan) {
    const uint32_t *dq = ls_dq4[cqm][pix_rem6[qp]];
    int qd = pix_div6[qp];
    for (int k = has_dc ? 1 : 0; k < 16; k++) {
      int v = scan[k];
      if (v) {
        /* FFmpeg zigzag_scan is transposed col-major to match h264_idct4_add & ls_dq4 */
        int z = pix_zz4[k];
        int j = (z >> 2) | ((z & 3) << 2);
        d[j] = ((int)((uint32_t)v * (dq[j] << qd) + 32u)) >> 6;
      }
    }
  }
  if (has_dc)
    d[0] = dc;
  h264_idct4_add(dst, stride, d);
}

static void pix_resid8_add(uint16_t *dst, int stride, const int16_t *scan,
                           int is_intra, int qp)
{
  int32_t d[64];
  memset(d, 0, sizeof(d));
  const uint32_t *dq = ls_dq8[is_intra ? 0 : 1][pix_rem6[qp]];
  int qd = pix_div6[qp];
  for (int k = 0; k < 64; k++) {
    int v = scan[k];
    if (v) {
      int z = pix_zz8[k];
      int j = (z >> 3) | ((z & 7) << 3);
      d[j] = ((int)((uint32_t)v * (dq[j] << qd) + 32u)) >> 6;
    }
  }
  h264_idct8_add(dst, stride, d);
}

/* Note: verify zz4/zz8 vs FFmpeg zigzag_scan! FFmpeg stores sl->mb transposed
   (col-major), so (x>>2)|((x<<2)&15) matches pix_zz4[k] directly! */

/* Motion compensation plan (max 16 partitions) */
static inline int pix_same_motion(const pix_mbinfo_t *m, int a, int b)
{
  return m->ref[0][a] == m->ref[0][b] && m->ref[1][a] == m->ref[1][b] &&
         m->mv[0][a][0] == m->mv[0][b][0] && m->mv[0][a][1] == m->mv[0][b][1] &&
         m->mv[1][a][0] == m->mv[1][b][0] && m->mv[1][a][1] == m->mv[1][b][1];
}

static int pix_rect_uniform(const pix_mbinfo_t *m, int x, int y, int w, int h)
{
  int a = y * 4 + x;
  for (int j = y; j < y + h; j++)
    for (int i = x; i < x + w; i++)
      if (!pix_same_motion(m, a, j * 4 + i))
        return 0;
  return 1;
}

static void pix_add_part(pix_part_t *parts, int *nparts, int x, int y, int pw, int ph)
{
  pix_part_t *pt = &parts[(*nparts)++];
  int bi = y * 4 + x;
  pt->x = (uint8_t)x; pt->y = (uint8_t)y;
  pt->w = (uint8_t)pw; pt->h = (uint8_t)ph;
  for (int l = 0; l < 2; l++) {
    pt->ref[l]   = ls_mbi_cur.ref[l][bi];
    pt->mv[l][0] = ls_mbi_cur.mv[l][bi][0];
    pt->mv[l][1] = ls_mbi_cur.mv[l][bi][1];
  }
}

static int pix_plan_mc(pix_part_t *parts)
{
  int n = 0;
  const pix_mbinfo_t *m = &ls_mbi_cur;
  if (pix_rect_uniform(m, 0, 0, 4, 4)) {
    pix_add_part(parts, &n, 0, 0, 4, 4);
  } else if (pix_rect_uniform(m, 0, 0, 4, 2) && pix_rect_uniform(m, 0, 2, 4, 2)) {
    pix_add_part(parts, &n, 0, 0, 4, 2);
    pix_add_part(parts, &n, 0, 2, 4, 2);
  } else if (pix_rect_uniform(m, 0, 0, 2, 4) && pix_rect_uniform(m, 2, 0, 2, 4)) {
    pix_add_part(parts, &n, 0, 0, 2, 4);
    pix_add_part(parts, &n, 2, 0, 2, 4);
  } else {
    for (int b8 = 0; b8 < 4; b8++) {
      int x = (b8 & 1) * 2, y = (b8 >> 1) * 2;
      if (pix_rect_uniform(m, x, y, 2, 2)) {
        pix_add_part(parts, &n, x, y, 2, 2);
      } else if (pix_rect_uniform(m, x, y, 2, 1) && pix_rect_uniform(m, x, y + 1, 2, 1)) {
        pix_add_part(parts, &n, x, y, 2, 1);
        pix_add_part(parts, &n, x, y + 1, 2, 1);
      } else if (pix_rect_uniform(m, x, y, 1, 2) && pix_rect_uniform(m, x + 1, y, 1, 2)) {
        pix_add_part(parts, &n, x, y, 1, 2);
        pix_add_part(parts, &n, x + 1, y, 1, 2);
      } else {
        for (int j = 0; j < 4; j++)
          pix_add_part(parts, &n, x + (j & 1), y + (j >> 1), 1, 1);
      }
    }
  }
  return n;
}

/* 10-bit deblocking (exact match to FFmpeg h264dsp_template.c) */
static inline int pix_mv_differ_gen(int a0, int a1, int b0, int b1,
                                    const int16_t amv0[2], const int16_t amv1[2],
                                    const int16_t bmv0[2], const int16_t bmv1[2])
{
  int v = (a0 != b0);
  if (!v && a0 != -1)
    v = (pix_abs(amv0[0] - bmv0[0]) >= 4 || pix_abs(amv0[1] - bmv0[1]) >= 4);
  if (!v)
    v = (a1 != b1) || (a1 != -1 && (pix_abs(amv1[0] - bmv1[0]) >= 4 || pix_abs(amv1[1] - bmv1[1]) >= 4));
  if (v) {
    if (a0 != b1 || a1 != b0)
      return 1;
    return (a0 != -1 && (pix_abs(amv0[0] - bmv1[0]) >= 4 || pix_abs(amv0[1] - bmv1[1]) >= 4)) ||
           (a1 != -1 && (pix_abs(amv1[0] - bmv0[0]) >= 4 || pix_abs(amv1[1] - bmv0[1]) >= 4));
  }
  return 0;
}

static uint32_t ls_col_mbt_pack[2][4] __attribute__((aligned(16)));
static uint32_t ls_col_ref_pack[2][2][4] __attribute__((aligned(16)));

static inline vec_int4 pix_vabs_i4(vec_int4 v)
{
  const vec_int4 zero = spu_splats(0);
  return spu_sel(v, spu_sub(zero, v), spu_cmpgt(zero, v));
}

static inline vec_int4 pix_vclamp_i4(vec_int4 v, vec_int4 lo, vec_int4 hi)
{
  v = spu_sel(v, hi, spu_cmpgt(v, hi));
  return spu_sel(v, lo, spu_cmpgt(lo, v));
}

static inline void pix_store_u16x8_al8(uint16_t *d, vec_ushort8 v)
{
  vec_ushort8 *ap = (vec_ushort8 *)((uintptr_t)d & ~(uintptr_t)15u);
  if (((uintptr_t)d & 15u) == 0u) {
    *ap = v;
  } else {
    const vec_uchar16 m_hi = { 0,0,0,0,0,0,0,0, 0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff };
    vec_ushort8 rot = (vec_ushort8)spu_rlqwbyte((vec_uchar16)v, 8);
    ap[0] = spu_sel(ap[0], rot, (vec_ushort8)m_hi);
    ap[1] = spu_sel(rot, ap[1], (vec_ushort8)m_hi);
  }
}

static inline vec_int4 pix_load_u16x4_i4(const uint16_t *p)
{
  const vec_uchar16 u_lo = { 0x80,0x80,0,1, 0x80,0x80,2,3, 0x80,0x80,4,5, 0x80,0x80,6,7 };
  vec_ushort8 v = load_u16x4(p);
  return (vec_int4)spu_shuffle((vec_uchar16)v, (vec_uchar16)v, u_lo);
}

static inline void pix_deb_unpack4x4(vec_ushort8 r0, vec_ushort8 r1, vec_ushort8 r2, vec_ushort8 r3,
                                     vec_int4 *c0, vec_int4 *c1, vec_int4 *c2, vec_int4 *c3)
{
  const vec_uchar16 u_lo = { 0x80,0x80,0,1, 0x80,0x80,2,3, 0x80,0x80,4,5, 0x80,0x80,6,7 };
  vec_int4 v0 = (vec_int4)spu_shuffle((vec_uchar16)r0, (vec_uchar16)r0, u_lo);
  vec_int4 v1 = (vec_int4)spu_shuffle((vec_uchar16)r1, (vec_uchar16)r1, u_lo);
  vec_int4 v2 = (vec_int4)spu_shuffle((vec_uchar16)r2, (vec_uchar16)r2, u_lo);
  vec_int4 v3 = (vec_int4)spu_shuffle((vec_uchar16)r3, (vec_uchar16)r3, u_lo);
  transpose4x4_i4(&v0, &v1, &v2, &v3);
  *c0 = v0; *c1 = v1; *c2 = v2; *c3 = v3;
}

static inline void pix_deb_pack4x4(vec_int4 c0, vec_int4 c1, vec_int4 c2, vec_int4 c3,
                                   vec_ushort8 *r0, vec_ushort8 *r1, vec_ushort8 *r2, vec_ushort8 *r3)
{
  transpose4x4_i4(&c0, &c1, &c2, &c3);
  *r0 = pack_i32x4_u16(c0);
  *r1 = pack_i32x4_u16(c1);
  *r2 = pack_i32x4_u16(c2);
  *r3 = pack_i32x4_u16(c3);
}

static inline void pix_filter_luma4_vec(vec_int4 p3, vec_int4 *p2_io, vec_int4 *p1_io, vec_int4 *p0_io,
                                        vec_int4 *q0_io, vec_int4 *q1_io, vec_int4 *q2_io, vec_int4 q3,
                                        int bs, int alpha, int beta, int tc0_8)
{
  const vec_int4 zero  = spu_splats(0);
  const vec_int4 vone  = spu_splats(1);
  const vec_int4 vtwo  = spu_splats(2);
  const vec_int4 vfour = spu_splats(4);
  const vec_int4 va    = spu_splats(alpha);
  const vec_int4 vb    = spu_splats(beta);

  vec_int4 p2 = *p2_io, p1 = *p1_io, p0 = *p0_io;
  vec_int4 q0 = *q0_io, q1 = *q1_io, q2 = *q2_io;

  vec_uint4 act = spu_and(spu_cmpgt(va, pix_vabs_i4(spu_sub(p0, q0))),
                  spu_and(spu_cmpgt(vb, pix_vabs_i4(spu_sub(p1, p0))),
                          spu_cmpgt(vb, pix_vabs_i4(spu_sub(q1, q0)))));
  if (bs < 4) {
    vec_uint4 ap = spu_cmpgt(vb, pix_vabs_i4(spu_sub(p2, p0)));
    vec_uint4 aq = spu_cmpgt(vb, pix_vabs_i4(spu_sub(q2, q0)));
    vec_int4 vtc0 = spu_splats(tc0_8 << g_bd_shift);
    vec_int4 tc = spu_add(vtc0, spu_add(spu_and((vec_int4)ap, vone), spu_and((vec_int4)aq, vone)));
    if (tc0_8) {
      vec_int4 ntc0 = spu_sub(zero, vtc0);
      vec_int4 avg_pq = spu_rlmaska(spu_add(spu_add(p0, q0), vone), -1);
      vec_int4 np1 = spu_add(p1, pix_vclamp_i4(spu_sub(spu_rlmaska(spu_add(p2, avg_pq), -1), p1), ntc0, vtc0));
      vec_int4 nq1 = spu_add(q1, pix_vclamp_i4(spu_sub(spu_rlmaska(spu_add(q2, avg_pq), -1), q1), ntc0, vtc0));
      *p1_io = spu_sel(p1, np1, spu_and(act, ap));
      *q1_io = spu_sel(q1, nq1, spu_and(act, aq));
    }
    vec_int4 delta = pix_vclamp_i4(
      spu_rlmaska(spu_add(spu_add(spu_sl(spu_sub(q0, p0), 2), spu_sub(p1, q1)), vfour), -3),
      spu_sub(zero, tc), tc);
    *p0_io = spu_sel(p0, clamp10_i4(spu_add(p0, delta)), act);
    *q0_io = spu_sel(q0, clamp10_i4(spu_sub(q0, delta)), act);
  } else {
    vec_uint4 strong = spu_cmpgt(spu_splats((alpha >> 2) + 2), pix_vabs_i4(spu_sub(p0, q0)));
    vec_uint4 sp = spu_and(act, spu_and(strong, spu_cmpgt(vb, pix_vabs_i4(spu_sub(p2, p0)))));
    vec_uint4 sq = spu_and(act, spu_and(strong, spu_cmpgt(vb, pix_vabs_i4(spu_sub(q2, q0)))));

    vec_int4 np0_w = spu_rlmaska(spu_add(spu_add(spu_sl(p1, 1), spu_add(p0, q1)), vtwo), -2);
    vec_int4 nq0_w = spu_rlmaska(spu_add(spu_add(spu_sl(q1, 1), spu_add(q0, p1)), vtwo), -2);

    vec_int4 s_p1p0q0 = spu_add(p1, spu_add(p0, q0));
    vec_int4 np0_s = spu_rlmaska(spu_add(spu_add(p2, spu_sl(s_p1p0q0, 1)), spu_add(q1, vfour)), -3);
    vec_int4 np1_s = spu_rlmaska(spu_add(spu_add(p2, s_p1p0q0), vtwo), -2);
    vec_int4 np2_s = spu_rlmaska(spu_add(spu_add(spu_sl(p3, 1), spu_add(spu_sl(p2, 1), p2)), spu_add(s_p1p0q0, vfour)), -3);

    vec_int4 s_p0q0q1 = spu_add(p0, spu_add(q0, q1));
    vec_int4 nq0_s = spu_rlmaska(spu_add(spu_add(p1, spu_sl(s_p0q0q1, 1)), spu_add(q2, vfour)), -3);
    vec_int4 nq1_s = spu_rlmaska(spu_add(spu_add(s_p0q0q1, q2), vtwo), -2);
    vec_int4 nq2_s = spu_rlmaska(spu_add(spu_add(spu_sl(q3, 1), spu_add(spu_sl(q2, 1), q2)), spu_add(s_p0q0q1, vfour)), -3);

    *p0_io = spu_sel(spu_sel(p0, np0_w, act), np0_s, sp);
    *p1_io = spu_sel(p1, np1_s, sp);
    *p2_io = spu_sel(p2, np2_s, sp);
    *q0_io = spu_sel(spu_sel(q0, nq0_w, act), nq0_s, sq);
    *q1_io = spu_sel(q1, nq1_s, sq);
    *q2_io = spu_sel(q2, nq2_s, sq);
  }
}

static inline void pix_filter_chroma4_vec(vec_int4 p1, vec_int4 *p0_io, vec_int4 *q0_io, vec_int4 q1,
                                          int bs, int alpha, int beta, int tc0_8, vec_uint4 mask)
{
  const vec_int4 zero  = spu_splats(0);
  const vec_int4 vtwo  = spu_splats(2);
  const vec_int4 vfour = spu_splats(4);
  const vec_int4 va    = spu_splats(alpha);
  const vec_int4 vb    = spu_splats(beta);

  vec_int4 p0 = *p0_io, q0 = *q0_io;
  vec_uint4 act = spu_and(mask,
                  spu_and(spu_cmpgt(va, pix_vabs_i4(spu_sub(p0, q0))),
                  spu_and(spu_cmpgt(vb, pix_vabs_i4(spu_sub(p1, p0))),
                          spu_cmpgt(vb, pix_vabs_i4(spu_sub(q1, q0))))));
  if (bs < 4) {
    vec_int4 tc = spu_splats((tc0_8 << g_bd_shift) + 1);
    vec_int4 delta = pix_vclamp_i4(
      spu_rlmaska(spu_add(spu_add(spu_sl(spu_sub(q0, p0), 2), spu_sub(p1, q1)), vfour), -3),
      spu_sub(zero, tc), tc);
    *p0_io = spu_sel(p0, clamp10_i4(spu_add(p0, delta)), act);
    *q0_io = spu_sel(q0, clamp10_i4(spu_sub(q0, delta)), act);
  } else {
    vec_int4 np0 = spu_rlmaska(spu_add(spu_add(spu_sl(p1, 1), spu_add(p0, q1)), vtwo), -2);
    vec_int4 nq0 = spu_rlmaska(spu_add(spu_add(spu_sl(q1, 1), spu_add(q0, p1)), vtwo), -2);
    *p0_io = spu_sel(p0, np0, act);
    *q0_io = spu_sel(q0, nq0, act);
  }
}

static void pix_deblock_mb(int mb_x, int mb_y)
{
  const pix_mbinfo_t *q = &ls_mbi_cur;
  const pix_mb_bot_t *t = &ls_top_nb[mb_x];
  uint8_t bs[2][4][4];

  for (int dir = 0; dir < 2; dir++) {
    for (int e = 0; e < 4; e++) {
      for (int s = 0; s < 4; s++) {
        if (e == 0) {
          if (dir ? (mb_y == 0) : (mb_x == 0)) {
            bs[dir][e][s] = 0;
            continue;
          }
          if (dir == 0) {
            int pb = s * 4 + 3, qb = s * 4;
            if ((ls_mbi_left.kind | q->kind) & PMK_INTRA)
              bs[0][0][s] = 4;
            else if (((ls_mbi_left.nz >> pb) & 1u) || ((q->nz >> qb) & 1u))
              bs[0][0][s] = 2;
            else
              bs[0][0][s] = (uint8_t)pix_mv_differ_gen(
                ls_mbi_left.refid[0][pb], ls_mbi_left.refid[1][pb],
                q->refid[0][qb], q->refid[1][qb],
                ls_mbi_left.mv[0][pb], ls_mbi_left.mv[1][pb],
                q->mv[0][qb], q->mv[1][qb]);
          } else {
            int qb = s;
            if ((t->kind | q->kind) & PMK_INTRA)
              bs[1][0][s] = 4;
            else if (((t->nz_bot >> s) & 1u) || ((q->nz >> qb) & 1u))
              bs[1][0][s] = 2;
            else
              bs[1][0][s] = (uint8_t)pix_mv_differ_gen(
                t->refid[0][s], t->refid[1][s],
                q->refid[0][qb], q->refid[1][qb],
                t->mv[0][s], t->mv[1][s],
                q->mv[0][qb], q->mv[1][qb]);
          }
        } else {
          if ((q->kind & PMK_T8) && (e & 1)) {
            bs[dir][e][s] = 0;
            continue;
          }
          int qb = dir ? (e * 4 + s) : (s * 4 + e);
          int pb = dir ? ((e - 1) * 4 + s) : (s * 4 + e - 1);
          if (q->kind & PMK_INTRA)
            bs[dir][e][s] = 3;
          else if (((q->nz >> pb) & 1u) || ((q->nz >> qb) & 1u))
            bs[dir][e][s] = 2;
          else
            bs[dir][e][s] = (uint8_t)pix_mv_differ_gen(
              q->refid[0][pb], q->refid[1][pb],
              q->refid[0][qb], q->refid[1][qb],
              q->mv[0][pb], q->mv[1][pb],
              q->mv[0][qb], q->mv[1][qb]);
        }
      }
    }
  }

  int qpl = (mb_x > 0) ? ls_mbi_left.qp : 0;
  int qpt = (mb_y > 0) ? t->qp : 0;
  int qp  = q->qp;
  int bds = g_bd_shift;
  int ao  = ls_phdr.alpha_offset - 6 * bds;
  int bo  = ls_phdr.beta_offset  - 6 * bds;
  const vec_uchar16 m_hi = { 0,0,0,0,0,0,0,0, 0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff };
  const vec_uint4 all_m  = { 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu };
  const vec_uint4 lo2_m  = { 0xffffffffu, 0xffffffffu, 0u, 0u };
  const vec_uint4 hi2_m  = { 0u, 0u, 0xffffffffu, 0xffffffffu };

  /* Vertical luma edges x = 0,4,8,12 then horizontal y = 0,4,8,12 */
  for (int e = 0; e < 4; e++) {
    const uint8_t *b = bs[0][e];
    if (!(b[0] | b[1] | b[2] | b[3]))
      continue;
    int qpp = e ? qp : qpl;
    int qpav = (qpp + qp + 1) >> 1;
    int ia = h264_clamp(qpav + ao, 0, 51);
    int ib = h264_clamp(qpav + bo, 0, 51);
    int alpha = (int)pix_deb_alpha[ia] << bds;
    int beta  = (int)pix_deb_beta[ib]  << bds;
    if (!alpha || !beta)
      continue;
    const uint8_t *tc0 = pix_deb_tc0[ia];
    for (int s = 0; s < 4; s++) {
      int bv = b[s];
      if (!bv) continue;
      uint16_t *base = &ls_deb_y[4 + s * 4][8 + e * 4 - 4];
      vec_ushort8 l0 = load_u16x8(base + 0 * 32);
      vec_ushort8 l1 = load_u16x8(base + 1 * 32);
      vec_ushort8 l2 = load_u16x8(base + 2 * 32);
      vec_ushort8 l3 = load_u16x8(base + 3 * 32);
      vec_int4 p3, p2, p1, p0, q0, q1, q2, q3;
      pix_deb_unpack4x4(l0, l1, l2, l3, &p3, &p2, &p1, &p0);
      pix_deb_unpack4x4((vec_ushort8)spu_slqwbyte((vec_uchar16)l0, 8),
                        (vec_ushort8)spu_slqwbyte((vec_uchar16)l1, 8),
                        (vec_ushort8)spu_slqwbyte((vec_uchar16)l2, 8),
                        (vec_ushort8)spu_slqwbyte((vec_uchar16)l3, 8),
                        &q0, &q1, &q2, &q3);
      pix_filter_luma4_vec(p3, &p2, &p1, &p0, &q0, &q1, &q2, q3,
                           bv, alpha, beta, bv < 4 ? tc0[bv - 1] : 0);
      vec_ushort8 ol0, ol1, ol2, ol3, or0, or1, or2, or3;
      pix_deb_pack4x4(p3, p2, p1, p0, &ol0, &ol1, &ol2, &ol3);
      pix_deb_pack4x4(q0, q1, q2, q3, &or0, &or1, &or2, &or3);
      pix_store_u16x8_al8(base + 0 * 32, spu_sel(ol0, or0, (vec_ushort8)m_hi));
      pix_store_u16x8_al8(base + 1 * 32, spu_sel(ol1, or1, (vec_ushort8)m_hi));
      pix_store_u16x8_al8(base + 2 * 32, spu_sel(ol2, or2, (vec_ushort8)m_hi));
      pix_store_u16x8_al8(base + 3 * 32, spu_sel(ol3, or3, (vec_ushort8)m_hi));
    }
  }

  for (int e = 0; e < 4; e++) {
    const uint8_t *b = bs[1][e];
    if (!(b[0] | b[1] | b[2] | b[3]))
      continue;
    int qpp = e ? qp : qpt;
    int qpav = (qpp + qp + 1) >> 1;
    int ia = h264_clamp(qpav + ao, 0, 51);
    int ib = h264_clamp(qpav + bo, 0, 51);
    int alpha = (int)pix_deb_alpha[ia] << bds;
    int beta  = (int)pix_deb_beta[ib]  << bds;
    if (!alpha || !beta)
      continue;
    const uint8_t *tc0 = pix_deb_tc0[ia];
    for (int s = 0; s < 4; s++) {
      int bv = b[s];
      if (!bv) continue;
      uint16_t *base = &ls_deb_y[4 + e * 4][8 + s * 4];
      vec_int4 p3 = pix_load_u16x4_i4(base - 4 * 32);
      vec_int4 p2 = pix_load_u16x4_i4(base - 3 * 32);
      vec_int4 p1 = pix_load_u16x4_i4(base - 2 * 32);
      vec_int4 p0 = pix_load_u16x4_i4(base - 1 * 32);
      vec_int4 q0 = pix_load_u16x4_i4(base + 0 * 32);
      vec_int4 q1 = pix_load_u16x4_i4(base + 1 * 32);
      vec_int4 q2 = pix_load_u16x4_i4(base + 2 * 32);
      vec_int4 q3 = pix_load_u16x4_i4(base + 3 * 32);
      pix_filter_luma4_vec(p3, &p2, &p1, &p0, &q0, &q1, &q2, q3,
                           bv, alpha, beta, bv < 4 ? tc0[bv - 1] : 0);
      if (bv == 4) {
        store_u16x4(base - 3 * 32, pack_i32x4_u16(p2));
        store_u16x4(base + 2 * 32, pack_i32x4_u16(q2));
      }
      store_u16x4(base - 2 * 32, pack_i32x4_u16(p1));
      store_u16x4(base - 1 * 32, pack_i32x4_u16(p0));
      store_u16x4(base + 0 * 32, pack_i32x4_u16(q0));
      store_u16x4(base + 1 * 32, pack_i32x4_u16(q1));
    }
  }

  for (int comp = 0; comp < 2; comp++) {
    uint16_t (*plane)[24] = comp ? ls_deb_cr : ls_deb_cb;
    int qq  = ls_phdr.chroma_qp_table[comp][qp];
    int qql = ls_phdr.chroma_qp_table[comp][qpl];
    int qqt = ls_phdr.chroma_qp_table[comp][qpt];
    for (int e = 0; e < 2; e++) {
      const uint8_t *b = bs[0][e * 2];
      if (!(b[0] | b[1] | b[2] | b[3]))
        continue;
      int qpp = e ? qq : qql;
      int qpav = (qpp + qq + 1) >> 1;
      int ia = h264_clamp(qpav + ao, 0, 51);
      int ib = h264_clamp(qpav + bo, 0, 51);
      int alpha = (int)pix_deb_alpha[ia] << bds;
      int beta  = (int)pix_deb_beta[ib]  << bds;
      if (!alpha || !beta)
        continue;
      const uint8_t *tc0 = pix_deb_tc0[ia];
      for (int s = 0; s < 2; s++) {
        int b0 = b[s * 2 + 0], b1 = b[s * 2 + 1];
        if (!(b0 | b1)) continue;
        uint16_t *base = &plane[4 + s * 4][8 + e * 4 - 4];
        vec_ushort8 l0 = load_u16x8(base + 0 * 24);
        vec_ushort8 l1 = load_u16x8(base + 1 * 24);
        vec_ushort8 l2 = load_u16x8(base + 2 * 24);
        vec_ushort8 l3 = load_u16x8(base + 3 * 24);
        vec_int4 p3, p2, p1, p0, q0, q1, q2, q3;
        pix_deb_unpack4x4(l0, l1, l2, l3, &p3, &p2, &p1, &p0);
        pix_deb_unpack4x4((vec_ushort8)spu_slqwbyte((vec_uchar16)l0, 8),
                          (vec_ushort8)spu_slqwbyte((vec_uchar16)l1, 8),
                          (vec_ushort8)spu_slqwbyte((vec_uchar16)l2, 8),
                          (vec_ushort8)spu_slqwbyte((vec_uchar16)l3, 8),
                          &q0, &q1, &q2, &q3);
        if (b0 == b1) {
          pix_filter_chroma4_vec(p1, &p0, &q0, q1, b0, alpha, beta, b0 < 4 ? tc0[b0 - 1] : 0, all_m);
        } else {
          if (b0) pix_filter_chroma4_vec(p1, &p0, &q0, q1, b0, alpha, beta, b0 < 4 ? tc0[b0 - 1] : 0, lo2_m);
          if (b1) pix_filter_chroma4_vec(p1, &p0, &q0, q1, b1, alpha, beta, b1 < 4 ? tc0[b1 - 1] : 0, hi2_m);
        }
        vec_ushort8 ol0, ol1, ol2, ol3, or0, or1, or2, or3;
        pix_deb_pack4x4(p3, p2, p1, p0, &ol0, &ol1, &ol2, &ol3);
        pix_deb_pack4x4(q0, q1, q2, q3, &or0, &or1, &or2, &or3);
        pix_store_u16x8_al8(base + 0 * 24, spu_sel(ol0, or0, (vec_ushort8)m_hi));
        pix_store_u16x8_al8(base + 1 * 24, spu_sel(ol1, or1, (vec_ushort8)m_hi));
        pix_store_u16x8_al8(base + 2 * 24, spu_sel(ol2, or2, (vec_ushort8)m_hi));
        pix_store_u16x8_al8(base + 3 * 24, spu_sel(ol3, or3, (vec_ushort8)m_hi));
      }
    }
    for (int e = 0; e < 2; e++) {
      const uint8_t *b = bs[1][e * 2];
      if (!(b[0] | b[1] | b[2] | b[3]))
        continue;
      int qpp = e ? qq : qqt;
      int qpav = (qpp + qq + 1) >> 1;
      int ia = h264_clamp(qpav + ao, 0, 51);
      int ib = h264_clamp(qpav + bo, 0, 51);
      int alpha = (int)pix_deb_alpha[ia] << bds;
      int beta  = (int)pix_deb_beta[ib]  << bds;
      if (!alpha || !beta)
        continue;
      const uint8_t *tc0 = pix_deb_tc0[ia];
      for (int s = 0; s < 2; s++) {
        int b0 = b[s * 2 + 0], b1 = b[s * 2 + 1];
        if (!(b0 | b1)) continue;
        uint16_t *base = &plane[4 + e * 4][8 + s * 4];
        vec_int4 p1 = pix_load_u16x4_i4(base - 2 * 24);
        vec_int4 p0 = pix_load_u16x4_i4(base - 1 * 24);
        vec_int4 q0 = pix_load_u16x4_i4(base + 0 * 24);
        vec_int4 q1 = pix_load_u16x4_i4(base + 1 * 24);
        if (b0 == b1) {
          pix_filter_chroma4_vec(p1, &p0, &q0, q1, b0, alpha, beta, b0 < 4 ? tc0[b0 - 1] : 0, all_m);
        } else {
          if (b0) pix_filter_chroma4_vec(p1, &p0, &q0, q1, b0, alpha, beta, b0 < 4 ? tc0[b0 - 1] : 0, lo2_m);
          if (b1) pix_filter_chroma4_vec(p1, &p0, &q0, q1, b1, alpha, beta, b1 < 4 ? tc0[b1 - 1] : 0, hi2_m);
        }
        store_u16x4(base - 1 * 24, pack_i32x4_u16(p0));
        store_u16x4(base + 0 * 24, pack_i32x4_u16(q0));
      }
    }
  }
}

static void pix_put_rows8_c(uint8_t *buf, uint64_t base_ea, int32_t ls,
                            int nrows, int count, mfc_list_element_t *lst, uint32_t tag)
{
  if (count == 4 || count == 2) {
    uint32_t rb = (uint32_t)count * 8u;
    for (int r = 0; r < nrows; r++) {
      lst[r].notify = 0; lst[r].size = rb;
      lst[r].eal = (uint32_t)(base_ea + (int64_t)r * ls);
    }
    mfc_putl(buf, base_ea, lst, (uint32_t)nrows * sizeof(mfc_list_element_t), tag, 0, 0);
  } else if (count == 3) {
    for (int r = 0; r < nrows; r++) {
      lst[r].notify = 0; lst[r].size = 16u;
      lst[r].eal = (uint32_t)(base_ea + (int64_t)r * ls);
    }
    mfc_putl(buf, base_ea, lst, (uint32_t)nrows * sizeof(mfc_list_element_t), tag, 0, 0);
    uint8_t *b1 = buf + nrows * 16;
    for (int r = 0; r < nrows; r++)
      mfc_put(b1 + r * 16, base_ea + 16u + (int64_t)r * ls, 8u, tag, 0, 0);
  } else {
    for (int r = 0; r < nrows; r++)
      mfc_put(buf + r * 16, base_ea + (int64_t)r * ls, 8u, tag, 0, 0);
  }
}

/* Flush finalized MBs + top-4 updated rows + row_nb + optional col fields */
static void pix_flush_batch(int mb_y, int x_start, int count, int total_mb_w,
                            int has_top4, int buf_idx, int *put_inflight, int final_row_flush)
{
  uint32_t tag = buf_idx ? TAG_PUT1 : TAG_PUT0;
  if (*put_inflight)
    spu_dma_wait(tag);

  if (count > 0) {
    if (g_bd_shift == 0) {
      static const vec_uchar16 pk = { 1,3,5,7,9,11,13,15, 17,19,21,23,25,27,29,31 };
      uint8_t *oy = ls_out8_y[buf_idx];
      uint8_t *oc = ls_out8_cb[buf_idx];
      uint8_t *or_ = ls_out8_cr[buf_idx];
      int yb = count * 16;
      for (int r = 0; r < 16; r++) {
        uint8_t *dy = oy + r * yb;
        for (int m = 0; m < count; m++) {
          const vec_uchar16 *sp = (const vec_uchar16 *)(const void *)ls_out[buf_idx][m].y[r];
          *(vec_uchar16 *)(dy + m * 16) = spu_shuffle(sp[0], sp[1], pk);
        }
      }
      int cs = (count == 4) ? 32 : 16;
      for (int r = 0; r < 8; r++) {
        for (int m = 0; m < count; m += 2) {
          if (m + 1 < count) {
            *(vec_uchar16 *)(oc + r * cs + m * 8) =
              spu_shuffle((vec_uchar16)(*(const vec_ushort8 *)ls_out[buf_idx][m].cb[r]),
                          (vec_uchar16)(*(const vec_ushort8 *)ls_out[buf_idx][m + 1].cb[r]), pk);
            *(vec_uchar16 *)(or_ + r * cs + m * 8) =
              spu_shuffle((vec_uchar16)(*(const vec_ushort8 *)ls_out[buf_idx][m].cr[r]),
                          (vec_uchar16)(*(const vec_ushort8 *)ls_out[buf_idx][m + 1].cr[r]), pk);
          } else {
            uint8_t *dc = (count == 3) ? (oc + 8 * 16 + r * 16) : (oc + r * 16);
            uint8_t *dr = (count == 3) ? (or_ + 8 * 16 + r * 16) : (or_ + r * 16);
            vec_uchar16 vc = spu_shuffle((vec_uchar16)(*(const vec_ushort8 *)ls_out[buf_idx][m].cb[r]),
                                         (vec_uchar16)(*(const vec_ushort8 *)ls_out[buf_idx][m].cb[r]), pk);
            vec_uchar16 vr = spu_shuffle((vec_uchar16)(*(const vec_ushort8 *)ls_out[buf_idx][m].cr[r]),
                                         (vec_uchar16)(*(const vec_ushort8 *)ls_out[buf_idx][m].cr[r]), pk);
            memcpy(dc, &vc, 8u);
            memcpy(dr, &vr, 8u);
          }
        }
      }

      uint64_t y_ea0  = ls_phdr.cur_data_ea[0] + (int64_t)(mb_y * 16) * ls_phdr.cur_ls[0] + (uint32_t)(x_start * 16);
      uint64_t cb_ea0 = ls_phdr.cur_data_ea[1] + (int64_t)(mb_y * 8)  * ls_phdr.cur_ls[1] + (uint32_t)(x_start * 8);
      uint64_t cr_ea0 = ls_phdr.cur_data_ea[2] + (int64_t)(mb_y * 8)  * ls_phdr.cur_ls[1] + (uint32_t)(x_start * 8);
      mfc_list_element_t *ly = &ls_put_lst[buf_idx][0][0];
      for (int r = 0; r < 16; r++) {
        ly[r].notify = 0; ly[r].size = (uint32_t)yb;
        ly[r].eal = (uint32_t)(y_ea0 + (int64_t)r * ls_phdr.cur_ls[0]);
      }
      mfc_putl(oy, y_ea0, ly, 16u * sizeof(mfc_list_element_t), tag, 0, 0);
      pix_put_rows8_c(oc,  cb_ea0, ls_phdr.cur_ls[1], 8, count, &ls_put_lst[buf_idx][1][0], tag);
      pix_put_rows8_c(or_, cr_ea0, ls_phdr.cur_ls[1], 8, count, &ls_put_lst[buf_idx][2][0], tag);

      if (has_top4) {
        uint8_t *t4y  = ls_top4_put8[buf_idx];
        uint8_t *t4cb = t4y + 4 * 64;
        uint8_t *t4cr = t4cb + 4 * 32;
        for (int r = 0; r < 4; r++) {
          for (int m = 0; m < count; m++) {
            const vec_uchar16 *sp = (const vec_uchar16 *)(const void *)&ls_top4_put[buf_idx][m][r * 16];
            *(vec_uchar16 *)(t4y + r * yb + m * 16) = spu_shuffle(sp[0], sp[1], pk);
          }
          for (int m = 0; m < count; m += 2) {
            if (m + 1 < count) {
              *(vec_uchar16 *)(t4cb + r * cs + m * 8) =
                spu_shuffle((vec_uchar16)(*(const vec_ushort8 *)&ls_top4_put[buf_idx][m][64 + r * 8]),
                            (vec_uchar16)(*(const vec_ushort8 *)&ls_top4_put[buf_idx][m + 1][64 + r * 8]), pk);
              *(vec_uchar16 *)(t4cr + r * cs + m * 8) =
                spu_shuffle((vec_uchar16)(*(const vec_ushort8 *)&ls_top4_put[buf_idx][m][96 + r * 8]),
                            (vec_uchar16)(*(const vec_ushort8 *)&ls_top4_put[buf_idx][m + 1][96 + r * 8]), pk);
            } else {
              uint8_t *dc = (count == 3) ? (t4cb + 4 * 16 + r * 16) : (t4cb + r * 16);
              uint8_t *dr = (count == 3) ? (t4cr + 4 * 16 + r * 16) : (t4cr + r * 16);
              vec_uchar16 vc = spu_shuffle((vec_uchar16)(*(const vec_ushort8 *)&ls_top4_put[buf_idx][m][64 + r * 8]),
                                           (vec_uchar16)(*(const vec_ushort8 *)&ls_top4_put[buf_idx][m][64 + r * 8]), pk);
              vec_uchar16 vr = spu_shuffle((vec_uchar16)(*(const vec_ushort8 *)&ls_top4_put[buf_idx][m][96 + r * 8]),
                                           (vec_uchar16)(*(const vec_ushort8 *)&ls_top4_put[buf_idx][m][96 + r * 8]), pk);
              memcpy(dc, &vc, 8u);
              memcpy(dr, &vr, 8u);
            }
          }
        }
        uint64_t ty_ea  = ls_phdr.cur_data_ea[0] + (int64_t)(mb_y * 16 - 4) * ls_phdr.cur_ls[0] + (uint32_t)(x_start * 16);
        uint64_t tcb_ea = ls_phdr.cur_data_ea[1] + (int64_t)(mb_y * 8 - 4)  * ls_phdr.cur_ls[1] + (uint32_t)(x_start * 8);
        uint64_t tcr_ea = ls_phdr.cur_data_ea[2] + (int64_t)(mb_y * 8 - 4)  * ls_phdr.cur_ls[1] + (uint32_t)(x_start * 8);
        mfc_list_element_t *tl = ls_top4_lst[buf_idx][0];
        for (int r = 0; r < 4; r++) {
          tl[r].notify = 0; tl[r].size = (uint32_t)yb;
          tl[r].eal = (uint32_t)(ty_ea + (int64_t)r * ls_phdr.cur_ls[0]);
        }
        mfc_putl(t4y, ty_ea, tl, 4u * sizeof(mfc_list_element_t), tag, 0, 0);
        pix_put_rows8_c(t4cb, tcb_ea, ls_phdr.cur_ls[1], 4, count, ls_top4_lst[buf_idx][1], tag);
        pix_put_rows8_c(t4cr, tcr_ea, ls_phdr.cur_ls[1], 4, count, ls_top4_lst[buf_idx][2], tag);
      }
    } else {
      uint64_t y_ea0  = ls_phdr.cur_data_ea[0] + (int64_t)(mb_y * 16) * ls_phdr.cur_ls[0] + (uint32_t)(x_start * 32);
      uint64_t cb_ea0 = ls_phdr.cur_data_ea[1] + (int64_t)(mb_y * 8)  * ls_phdr.cur_ls[1] + (uint32_t)(x_start * 16);
      uint64_t cr_ea0 = ls_phdr.cur_data_ea[2] + (int64_t)(mb_y * 8)  * ls_phdr.cur_ls[1] + (uint32_t)(x_start * 16);

      for (int m = 0; m < count; m++) {
        mfc_list_element_t *ly = &ls_put_lst[buf_idx][m][0];
        mfc_list_element_t *lc = &ls_put_lst[buf_idx][m][16];
        mfc_list_element_t *lr = &ls_put_lst[buf_idx][m][24];
        for (int r = 0; r < 16; r++) {
          ly[r].notify = 0; ly[r].size = 32u;
          ly[r].eal = (uint32_t)(y_ea0 + (uint32_t)m * 32u + (int64_t)r * ls_phdr.cur_ls[0]);
        }
        mfc_putl(ls_out[buf_idx][m].y, y_ea0 + (uint32_t)m * 32u,
                 ly, 16u * sizeof(mfc_list_element_t), tag, 0, 0);

        for (int r = 0; r < 8; r++) {
          lc[r].notify = 0; lc[r].size = 16u;
          lc[r].eal = (uint32_t)(cb_ea0 + (uint32_t)m * 16u + (int64_t)r * ls_phdr.cur_ls[1]);
        }
        mfc_putl(ls_out[buf_idx][m].cb, cb_ea0 + (uint32_t)m * 16u,
                 lc, 8u * sizeof(mfc_list_element_t), tag, 0, 0);

        for (int r = 0; r < 8; r++) {
          lr[r].notify = 0; lr[r].size = 16u;
          lr[r].eal = (uint32_t)(cr_ea0 + (uint32_t)m * 16u + (int64_t)r * ls_phdr.cur_ls[1]);
        }
        mfc_putl(ls_out[buf_idx][m].cr, cr_ea0 + (uint32_t)m * 16u,
                 lr, 8u * sizeof(mfc_list_element_t), tag, 0, 0);

        if (has_top4) {
          mfc_list_element_t *tl = ls_top4_lst[buf_idx][m];
          uint64_t ty_ea  = ls_phdr.cur_data_ea[0] + (int64_t)(mb_y * 16 - 4) * ls_phdr.cur_ls[0] + (uint32_t)((x_start + m) * 32);
          uint64_t tcb_ea = ls_phdr.cur_data_ea[1] + (int64_t)(mb_y * 8 - 4)  * ls_phdr.cur_ls[1] + (uint32_t)((x_start + m) * 16);
          uint64_t tcr_ea = ls_phdr.cur_data_ea[2] + (int64_t)(mb_y * 8 - 4)  * ls_phdr.cur_ls[1] + (uint32_t)((x_start + m) * 16);
          for (int r = 0; r < 4; r++) {
            tl[r].notify = 0; tl[r].size = 32u;
            tl[r].eal = (uint32_t)(ty_ea + (int64_t)r * ls_phdr.cur_ls[0]);
            tl[4 + r].notify = 0; tl[4 + r].size = 16u;
            tl[4 + r].eal = (uint32_t)(tcb_ea + (int64_t)r * ls_phdr.cur_ls[1]);
            tl[8 + r].notify = 0; tl[8 + r].size = 16u;
            tl[8 + r].eal = (uint32_t)(tcr_ea + (int64_t)r * ls_phdr.cur_ls[1]);
          }
          mfc_putl(ls_top4_put[buf_idx][m], ty_ea, tl, 12u * sizeof(mfc_list_element_t), tag, 0, 0);
        }
      }
    }

    /* Publish row_nb (64 B/MB) + unfiltered bottom row */
    uint64_t nb_ea = ls_phdr.row_nb_ea + (uint64_t)mb_y * PIX_NB_ROW_BYTES + (uint64_t)x_start * 64u;
    mfc_put(ls_bot_out[buf_idx], nb_ea, (uint32_t)count * 64u, tag, 0, 0);

    uint64_t unf_base = ls_phdr.row_unfilt_ea + (uint64_t)mb_y * PIX_UNFILT_ROW_BYTES;
    mfc_put(&ls_unfilt_y[x_start * 16], unf_base + (uint64_t)x_start * 32u, (uint32_t)count * 32u, tag, 0, 0);
    mfc_put(&ls_unfilt_cb[x_start * 8], unf_base + 4096u + (uint64_t)x_start * 16u, (uint32_t)count * 16u, tag, 0, 0);
    mfc_put(&ls_unfilt_cr[x_start * 8], unf_base + 6144u + (uint64_t)x_start * 16u, (uint32_t)count * 16u, tag, 0, 0);

    /* Optional colocated DPB fields for reference pictures */
    if (ls_phdr.write_col) {
      int bs = ls_phdr.b_stride;
      for (int l = 0; l < 2; l++) {
        for (int r = 0; r < 4; r++) {
          uint64_t mv_ea = ls_phdr.cur_mv_ea[l] + (uint64_t)((mb_y * 4 + r) * bs + x_start * 4) * 4u;
          mfc_put(ls_col_mv[buf_idx][l][r], mv_ea, (uint32_t)count * 16u, tag, 0, 0);
        }
      }
      uint64_t mbt_ea0 = ls_phdr.cur_mb_type_ea + (uint64_t)(x_start + mb_y * ls_phdr.mb_stride) * 4u;
      if (count == H264_OUT_BATCH && (mbt_ea0 & 15u) == 0u) {
        for (int m = 0; m < H264_OUT_BATCH; m++)
          ls_col_mbt_pack[buf_idx][m] = ls_col_mbt[buf_idx][m][0];
        mfc_put(ls_col_mbt_pack[buf_idx], mbt_ea0, 16u, tag, 0, 0);
      } else {
        for (int m = 0; m < count; m++) {
          int mb_xy = (x_start + m) + mb_y * ls_phdr.mb_stride;
          uint64_t mbt_ea = ls_phdr.cur_mb_type_ea + (uint64_t)mb_xy * 4u;
          uint32_t mw = (uint32_t)((mbt_ea & 15u) >> 2);
          ls_col_mbt[buf_idx][m][mw] = ls_col_mbt[buf_idx][m][0];
          mfc_put(&ls_col_mbt[buf_idx][m][mw], mbt_ea, 4u, tag, 0, 0);
        }
      }
      for (int l = 0; l < 2; l++) {
        uint64_t ref_ea0 = ls_phdr.cur_ref_ea[l] + (uint64_t)(x_start + mb_y * ls_phdr.mb_stride) * 4u;
        if (count == H264_OUT_BATCH && (ref_ea0 & 15u) == 0u) {
          for (int m = 0; m < H264_OUT_BATCH; m++)
            ls_col_ref_pack[buf_idx][l][m] = ls_col_ref[buf_idx][l][m][0];
          mfc_put(ls_col_ref_pack[buf_idx][l], ref_ea0, 16u, tag, 0, 0);
        } else {
          for (int m = 0; m < count; m++) {
            int mb_xy = (x_start + m) + mb_y * ls_phdr.mb_stride;
            uint64_t ref_ea = ls_phdr.cur_ref_ea[l] + (uint64_t)mb_xy * 4u;
            uint32_t rw = (uint32_t)((ref_ea & 15u) >> 2);
            ls_col_ref[buf_idx][l][m][rw] = ls_col_ref[buf_idx][l][m][0];
            mfc_put(&ls_col_ref[buf_idx][l][m][rw], ref_ea, 4u, tag, 0, 0);
          }
        }
      }
    }

    publish_row_prog(ls_phdr.row_prog_ea, mb_y, (uint32_t)(x_start + count), buf_idx, tag);
    *put_inflight = 1;
  }

  if (final_row_flush) {
    /* Ensure BOTH row_prog slots report mb_w so CABAC ring reclaim wakes up cleanly */
    if (*put_inflight) {
      spu_dma_wait(tag);
      *put_inflight = 0;
    }
    int other = buf_idx ^ 1;
    publish_row_prog(ls_phdr.row_prog_ea, mb_y, (uint32_t)total_mb_w, buf_idx, tag);
    spu_dma_wait(tag);
    publish_row_prog(ls_phdr.row_prog_ea, mb_y, (uint32_t)total_mb_w, other, other ? TAG_PUT1 : TAG_PUT0);
    spu_dma_wait(other ? TAG_PUT1 : TAG_PUT0);
  }
}

static void pix_stage_push_prev(int mb_y, int prev_x, int *batch_x0, int *batch_n,
                                int *out_buf, int put_inflight[2], int final_mb)
{
  int bn = *batch_n;
  int ob = *out_buf;
  ls_out[ob][bn] = ls_prev_mb;
  (*batch_n)++;
  if (*batch_n == H264_OUT_BATCH || final_mb) {
    pix_flush_batch(mb_y, *batch_x0, *batch_n, ls_phdr.mb_w,
                    (mb_y > 0 && ls_phdr.enable_deblock), ob, &put_inflight[ob], final_mb);
    if (!final_mb) {
      *out_buf ^= 1;
      *batch_x0 = prev_x + 1;
      *batch_n = 0;
    }
  }
}

static uint32_t pix_unpack_pcm_10(const uint8_t *src, uint16_t *y_dst, int ys,
                                  uint16_t *cb_dst, uint16_t *cr_dst, int cs)
{
  uint16_t s[384];
  const uint8_t *b = src;
  for (int i = 0; i < 384; i += 4, b += 5) {
    s[i + 0] = (uint16_t)(((uint32_t)b[0] << 2) | ((uint32_t)b[1] >> 6));
    s[i + 1] = (uint16_t)((((uint32_t)b[1] & 0x3Fu) << 4) | ((uint32_t)b[2] >> 4));
    s[i + 2] = (uint16_t)((((uint32_t)b[2] & 0x0Fu) << 6) | ((uint32_t)b[3] >> 2));
    s[i + 3] = (uint16_t)((((uint32_t)b[3] & 0x03u) << 8) | (uint32_t)b[4]);
  }
  for (int r = 0; r < 16; r++)
    memcpy(y_dst + r * ys, &s[r * 16], 32u);
  for (int r = 0; r < 8; r++) {
    memcpy(cb_dst + r * cs, &s[256 + r * 8], 16u);
    memcpy(cr_dst + r * cs, &s[320 + r * 8], 16u);
  }
  return 0u;
}

static uint32_t pix_unpack_pcm_8(const uint8_t *src, uint16_t *y_dst, int ys,
                                 uint16_t *cb_dst, uint16_t *cr_dst, int cs)
{
  for (int r = 0; r < 16; r++)
    for (int x = 0; x < 16; x++)
      y_dst[r * ys + x] = (uint16_t)src[r * 16 + x];
  for (int r = 0; r < 8; r++) {
    for (int x = 0; x < 8; x++) {
      cb_dst[r * cs + x] = (uint16_t)src[256 + r * 8 + x];
      cr_dst[r * cs + x] = (uint16_t)src[320 + r * 8 + x];
    }
  }
  return 0u;
}

uint32_t h264_spu_pix_rows(const h264_spu_job_t *j)
{
  spu_dma_get_sync(&ls_phdr, j->hdr_ea, sizeof(ls_phdr), PIX_TAG_META);
  g_bd_shift = (ls_phdr.bit_depth == 8) ? 0 : 2;
  g_max_px   = (ls_phdr.bit_depth == 8) ? 255 : 1023;
  g_mid_px   = (ls_phdr.bit_depth == 8) ? 128 : 512;
  g_vmax_i4  = spu_splats(g_max_px);
  g_vmax_s8  = spu_splats((int16_t)g_max_px);
  pix_init_dequant();

  const int mb_w = ls_phdr.mb_w;
  const int mb_h = ls_phdr.mb_h;
  const int pw   = ls_phdr.width;
  const int ph   = ls_phdr.height;
  const int cw   = pw >> 1;
  const int ch   = ph >> 1;
  const int slice_type = ls_phdr.slice_type;
  const int enable_dbk = ls_phdr.enable_deblock;

  for (int mb_y = (int)j->row_start; mb_y < mb_h; mb_y += (int)j->row_step) {
    h264_cabac_row_entry_t re;
    int rerr = pix_wait_cabac_row(mb_y, &re);
    if (rerr != 0)
      return (uint32_t)rerr;

    pix_ring_rd_t rr;
    prr_init(&rr, ls_phdr.ring_ea, ls_phdr.ring_bytes, re.off, re.bytes);

    int out_buf = 0, batch_x0 = 0, batch_n = 0;
    int put_inflight[2] = { 0, 0 };
    int top_fetched = 0, top_meta_inf = 0;
    int top4_inf[2] = { 0, 0 };
    int err = 0;

    for (int mb_x = 0; mb_x < mb_w; mb_x++) {
      if (mb_y > 0) {
        int need = (mb_x + 2 < mb_w) ? (mb_x + 2) : mb_w;
        if (top_fetched < need) {
          uint32_t ready = pix_wait_row_ready(mb_y - 1, (uint32_t)need, (uint32_t)mb_w);
          int cnt = (int)ready - top_fetched;
          if (top_meta_inf) {
            spu_dma_wait(PIX_TAG_META);
            top_meta_inf = 0;
          }
          uint64_t nb_ea  = ls_phdr.row_nb_ea + (uint64_t)(mb_y - 1) * PIX_NB_ROW_BYTES + (uint64_t)top_fetched * 64u;
          uint64_t unf_ea = ls_phdr.row_unfilt_ea + (uint64_t)(mb_y - 1) * PIX_UNFILT_ROW_BYTES;
          mfc_get(&ls_top_nb[top_fetched], nb_ea, (uint32_t)cnt * 64u, PIX_TAG_META, 0, 0);
          mfc_get(&ls_top_unf_y[top_fetched * 16], unf_ea + (uint64_t)top_fetched * 32u, (uint32_t)cnt * 32u, PIX_TAG_META, 0, 0);
          mfc_get(&ls_top_unf_cb[top_fetched * 8], unf_ea + 4096u + (uint64_t)top_fetched * 16u, (uint32_t)cnt * 16u, PIX_TAG_META, 0, 0);
          mfc_get(&ls_top_unf_cr[top_fetched * 8], unf_ea + 6144u + (uint64_t)top_fetched * 16u, (uint32_t)cnt * 16u, PIX_TAG_META, 0, 0);
          top_fetched = (int)ready;
          top_meta_inf = 1;
        }
        if (enable_dbk) {
          if (mb_x == 0 && !top4_inf[0]) {
            pix_start_top4_get(0, mb_y, 0, PIX_TAG_DBK);
            top4_inf[0] = 1;
          }
          if (mb_x + 1 < mb_w) {
            int nslot = (mb_x + 1) & 1;
            if (!top4_inf[nslot]) {
              pix_start_top4_get(mb_x + 1, mb_y, nslot, nslot ? PIX_TAG_DBK1 : PIX_TAG_DBK);
              top4_inf[nslot] = 1;
            }
          }
        }
      }

      /* Read dense CABAC MB record (overlapped with top_meta & top4 prefetches) */
      prr_read(&rr, ls_mb_rec, H264_MBH_SIZE * 2u);
      int rec_len = (int)(uint16_t)ls_mb_rec[H264_MBH_LEN];
      if (rec_len < H264_MBH_SIZE || rec_len > 1024 ||
          ls_mb_rec[H264_MBH_ADDR] != (int16_t)(mb_x + mb_y * mb_w)) {
        err = H264_CABAC_ERR_OVERRUN;
        break;
      }
      if (rec_len > H264_MBH_SIZE)
        prr_read(&rr, ls_mb_rec + H264_MBH_SIZE, (uint32_t)(rec_len - H264_MBH_SIZE) * 2u);
      if (top_meta_inf) {
        spu_dma_wait(PIX_TAG_META);
        top_meta_inf = 0;
      }

      pix_blocks_t blk;
      if (pix_walk_record(ls_mb_rec, &blk) != 0) {
        err = H264_CABAC_ERR_OVERRUN;
        break;
      }

      int mbt   = ls_mb_rec[H264_MBH_TYPE];
      int cbp   = ls_mb_rec[H264_MBH_CBP];
      int qp    = ls_mb_rec[H264_MBH_QP];
      int flags = ls_mb_rec[H264_MBH_FLAGS];
      int t8    = (flags & H264_MBF_OUT_T8) != 0;

      memset(ls_mbi_cur.ipred, -1, sizeof(ls_mbi_cur.ipred));
      ls_mbi_cur.kind = 0;
      ls_mbi_cur.qp   = (int8_t)qp;
      ls_mbi_cur.nz   = (uint16_t)ls_mb_rec[H264_MBH_CBF_LUMA];
      ls_mbi_cur.ff_mb_type = 0u;

      uint16_t *mb_y_dst  = &ls_y[1][H264_LS_ORIG_X];
      uint16_t *mb_cb_dst = &ls_cb[1][H264_LS_ORIG_X];
      uint16_t *mb_cr_dst = &ls_cr[1][H264_LS_ORIG_X];

      if (flags & H264_MBF_OUT_PCM) {
        ls_mbi_cur.kind = PMK_INTRA | PMK_PCM;
        ls_mbi_cur.qp   = 0;
        ls_mbi_cur.nz   = 0xFFFFu;
        ls_mbi_cur.ff_mb_type = FF_MB_TYPE_INTRA_PCM;
        pix_clear_motion(&ls_mbi_cur);
        if (g_bd_shift == 0)
          pix_unpack_pcm_8((const uint8_t *)blk.pcm, mb_y_dst, H264_LS_STRIDE_Y,
                           mb_cb_dst, mb_cr_dst, H264_LS_STRIDE_C);
        else
          pix_unpack_pcm_10((const uint8_t *)blk.pcm, mb_y_dst, H264_LS_STRIDE_Y,
                            mb_cb_dst, mb_cr_dst, H264_LS_STRIDE_C);
      } else if (mbt >= 100) {
        /* INTRA MB */
        int it = mbt - 100;
        ls_mbi_cur.kind = PMK_INTRA;
        pix_clear_motion(&ls_mbi_cur);

        /* Load unfiltered borders into ls_y/cb/cr */
        if (mb_x > 0) {
          for (int r = 0; r < 16; r++) ls_y[1 + r][H264_LS_ORIG_X - 1] = ls_left_y[r];
          for (int r = 0; r < 8; r++) {
            ls_cb[1 + r][H264_LS_ORIG_X - 1] = ls_left_cb[r];
            ls_cr[1 + r][H264_LS_ORIG_X - 1] = ls_left_cr[r];
          }
        }
        if (mb_y > 0) {
          int x0 = (mb_x > 0) ? (mb_x * 16 - 1) : 0;
          int x1 = (mb_x * 16 + 32 < pw) ? (mb_x * 16 + 31) : (pw - 1);
          memcpy(&ls_y[0][mb_x > 0 ? (H264_LS_ORIG_X - 1) : H264_LS_ORIG_X],
                 &ls_top_unf_y[x0], (size_t)(x1 - x0 + 1) * 2u);
          int cx0 = (mb_x > 0) ? (mb_x * 8 - 1) : 0;
          int cx1 = (mb_x * 8 + 8 < cw) ? (mb_x * 8 + 7) : (cw - 1);
          memcpy(&ls_cb[0][mb_x > 0 ? (H264_LS_ORIG_X - 1) : H264_LS_ORIG_X],
                 &ls_top_unf_cb[cx0], (size_t)(cx1 - cx0 + 1) * 2u);
          memcpy(&ls_cr[0][mb_x > 0 ? (H264_LS_ORIG_X - 1) : H264_LS_ORIG_X],
                 &ls_top_unf_cr[cx0], (size_t)(cx1 - cx0 + 1) * 2u);
        }

        int cmode = pix_remap_c_mode(ls_mb_rec[H264_MBH_CPRED], mb_y > 0, mb_x > 0);
        h264_pred8x8_chroma(mb_cb_dst, H264_LS_STRIDE_C, cmode);
        h264_pred8x8_chroma(mb_cr_dst, H264_LS_STRIDE_C, cmode);

        if (it == 0) {
          ls_mbi_cur.kind |= PMK_INXN | (t8 ? PMK_T8 : 0);
          ls_mbi_cur.ff_mb_type = FF_MB_TYPE_INTRA4x4 | (t8 ? FF_MB_TYPE_8x8DCT : 0u);
          int nb = t8 ? 4 : 16;
          for (int k = 0; k < nb; k++) {
            int raw = (ls_mb_rec[H264_MBH_IPRED0 + (k >> 2)] >> ((k & 3) * 4)) & 15;
            int bx4 = t8 ? ((k & 1) * 2) : (((k >> 2) & 1) * 2 + (k & 1));
            int by4 = t8 ? ((k >> 1) * 2) : (((k >> 3) & 1) * 2 + ((k >> 1) & 1));
            int pm  = pix_pred_imode(mb_x, mb_y, bx4, by4);
            int mode = (raw == 8) ? pm : (raw < pm ? raw : raw + 1);
            if (t8) {
              ls_mbi_cur.ipred[by4 * 4 + bx4] = ls_mbi_cur.ipred[by4 * 4 + bx4 + 1] =
              ls_mbi_cur.ipred[(by4 + 1) * 4 + bx4] = ls_mbi_cur.ipred[(by4 + 1) * 4 + bx4 + 1] = (int8_t)mode;
              int tr = (k == 0) ? (mb_y > 0) : (k == 1) ? (mb_y > 0 && mb_x + 1 < mb_w) : (k == 2);
              int tl = (k == 0) ? (mb_y > 0 && mb_x > 0) : (k == 1) ? (mb_y > 0) : (k == 2) ? (mb_x > 0) : 1;
              int rm = pix_remap_i4_mode(mode, bx4 * 4, by4 * 4, mb_y > 0, mb_x > 0);
              h264_pred8x8l(mb_y_dst + (by4 * 4) * H264_LS_STRIDE_Y + (bx4 * 4), H264_LS_STRIDE_Y, rm, tl, tr);
              if (blk.luma8[k])
                pix_resid8_add(mb_y_dst + (by4 * 4) * H264_LS_STRIDE_Y + (bx4 * 4), H264_LS_STRIDE_Y, blk.luma8[k], 1, qp);
            } else {
              static const int8_t tr4[16] = { 1,1,1,0, 1,1,1,0, 1,1,1,0, 1,0,1,0 };
              ls_mbi_cur.ipred[by4 * 4 + bx4] = (int8_t)mode;
              int tr = tr4[k];
              if (by4 == 0 && (k == 0 || k == 1 || k == 4)) tr = (mb_y > 0);
              if (k == 5) tr = (mb_y > 0 && mb_x + 1 < mb_w);
              int rm = pix_remap_i4_mode(mode, bx4 * 4, by4 * 4, mb_y > 0, mb_x > 0);
              h264_pred4x4(mb_y_dst + (by4 * 4) * H264_LS_STRIDE_Y + (bx4 * 4), H264_LS_STRIDE_Y, rm, tr);
              if (blk.luma4[k])
                pix_resid4_add(mb_y_dst + (by4 * 4) * H264_LS_STRIDE_Y + (bx4 * 4), H264_LS_STRIDE_Y, blk.luma4[k], 0, qp, 0, 0);
            }
          }
        } else {
          /* I_16x16 */
          ls_mbi_cur.kind |= PMK_I16;
          ls_mbi_cur.ff_mb_type = FF_MB_TYPE_INTRA16x16;
          int im = pix_remap_i16_mode((it - 1) & 3, mb_y > 0, mb_x > 0);
          h264_pred16x16(mb_y_dst, H264_LS_STRIDE_Y, im);
          int32_t dc[16];
          memset(dc, 0, sizeof(dc));
          if (blk.lumadc)
            pix_luma_dc_raster(dc, blk.lumadc, qp);
          for (int k = 0; k < 16; k++) {
            int bx, by;
            blk_xy4(k, &bx, &by);
            int dcv = dc[(by >> 2) * 4 + (bx >> 2)];
            if (blk.luma4[k] || dcv)
              pix_resid4_add(mb_y_dst + by * H264_LS_STRIDE_Y + bx, H264_LS_STRIDE_Y, blk.luma4[k], 0, qp, 1, dcv);
          }
        }
        /* Chroma residual (intra) */
        for (int comp = 0; comp < 2; comp++) {
          int qpc = ls_phdr.chroma_qp_table[comp][qp];
          int32_t dc[4] = { 0, 0, 0, 0 };
          uint16_t *dst = comp ? mb_cr_dst : mb_cb_dst;
          if (blk.cdc[comp])
            pix_chroma_dc_10(dc, blk.cdc[comp], comp, 1, qpc);
          for (int i = 0; i < 4; i++) {
            if (blk.cac[comp][i] || dc[i])
              pix_resid4_add(dst + ((i >> 1) * 4) * H264_LS_STRIDE_C + (i & 1) * 4,
                             H264_LS_STRIDE_C, blk.cac[comp][i], comp + 1, qpc, 1, dc[i]);
          }
        }
      } else {
        /* INTER MB (Stage A motion derivation) */
        if (mbt == H264_MBT_SKIP) ls_mbi_cur.kind |= PMK_SKIP;
        if (t8) ls_mbi_cur.kind |= PMK_T8;
        pix_clear_motion(&ls_mbi_cur);
        const int16_t *mvd = blk.mvd;

        if (mbt == H264_MBT_SKIP && slice_type == H264_CABAC_SLICE_P) {
          ls_mbi_cur.ff_mb_type = FF_MB_TYPE_SKIP | FF_MB_TYPE_16x16 | FF_MB_TYPE_P0L0;
          int r[3], mv[3][2], px, py;
          pix_neighbours(mb_x, mb_y, mb_w, 0, 0, 0, 4, 0, r, mv);
          int zero = (r[0] == -2 || r[1] == -2 ||
                      (r[0] == 0 && (mv[0][0] | mv[0][1]) == 0) ||
                      (r[1] == 0 && (mv[1][0] | mv[1][1]) == 0));
          if (zero) { px = 0; py = 0; }
          else pix_pred_from(r, (const int (*)[2])mv, 0, 0, &px, &py);
          pix_set_motion(&ls_mbi_cur, 0, 0, 0, 4, 4, 0, px, py);
        } else if (slice_type == H264_CABAC_SLICE_B && (mbt == H264_MBT_SKIP || mbt == 0)) {
          ls_mbi_cur.ff_mb_type = (mbt == H264_MBT_SKIP ? FF_MB_TYPE_SKIP : 0u) |
                                  FF_MB_TYPE_DIRECT2 | FF_MB_TYPE_16x16 | FF_MB_TYPE_L0L1;
          if (ls_phdr.direct_spatial)
            pix_direct_spatial(mb_x, mb_y, mb_w, 15);
          else if (pix_direct_temporal(mb_x, mb_y, 15) < 0) {
            err = H264_CABAC_ERR_REF;
            break;
          }
        } else if ((slice_type == H264_CABAC_SLICE_P && mbt == 3) || mbt == 22) {
          ls_mbi_cur.ff_mb_type = (slice_type == H264_CABAC_SLICE_P) ? pix_p_mbt[3] : pix_b_mbt[22];
          int sub[4], pred[4], shape[4], dmask = 0;
          for (int b8 = 0; b8 < 4; b8++) {
            sub[b8]   = ls_mb_rec[H264_MBH_SUB0 + b8];
            pred[b8]  = (slice_type == H264_CABAC_SLICE_P) ? 1 : pix_bsub_pred[sub[b8]];
            shape[b8] = (slice_type == H264_CABAC_SLICE_P) ? sub[b8] : pix_bsub_shape[sub[b8]];
            if (!pred[b8]) dmask |= 1 << b8;
          }
          if (dmask) {
            if (ls_phdr.direct_spatial)
              pix_direct_spatial(mb_x, mb_y, mb_w, dmask);
            else if (pix_direct_temporal(mb_x, mb_y, dmask) < 0) {
              err = H264_CABAC_ERR_REF;
              break;
            }
          }
          for (int l = 0; l < 2; l++) {
            for (int b8 = 0; b8 < 4; b8++) {
              if ((pred[b8] >> l) & 1) {
                int r = (int)((uint16_t)ls_mb_rec[H264_MBH_REF0 + b8] >> (8 * l)) & 0xFF;
                if (r >= ls_phdr.num_ref[l]) { err = H264_CABAC_ERR_REF; break; }
                pix_set_motion(&ls_mbi_cur, l, (b8 & 1) * 2, (b8 >> 1) * 2, 2, 2, r, 0, 0);
              } else if (pred[b8]) {
                pix_set_motion(&ls_mbi_cur, l, (b8 & 1) * 2, (b8 >> 1) * 2, 2, 2, -1, 0, 0);
              }
            }
            if (err) break;
          }
          if (err) break;
          for (int l = 0; l < 2; l++) {
            for (int b8 = 0; b8 < 4; b8++) {
              if (!((pred[b8] >> l) & 1)) continue;
              int sh = shape[b8];
              for (int k = 0; k < pix_shape_n[sh]; k++) {
                const uint8_t *sp = pix_sub_part[sh][k];
                int x = (b8 & 1) * 2 + sp[0], y = (b8 >> 1) * 2 + sp[1], mx, my;
                int r = ls_mbi_cur.ref[l][y * 4 + x];
                pix_pred_mv(mb_x, mb_y, mb_w, l, r, x, y, sp[2], 0, &mx, &my);
                mx += *mvd++; my += *mvd++;
                pix_set_motion(&ls_mbi_cur, l, x, y, sp[2], sp[3], r, mx, my);
              }
            }
          }
        } else {
          ls_mbi_cur.ff_mb_type = (slice_type == H264_CABAC_SLICE_P) ? pix_p_mbt[mbt] : pix_b_mbt[mbt];
          int shape = (slice_type == H264_CABAC_SLICE_P) ? mbt : pix_b_shape[mbt];
          int np = shape ? 2 : 1;
          int pr[2];
          pr[0] = (slice_type == H264_CABAC_SLICE_P) ? 1 : pix_b_pred[mbt][0];
          pr[1] = (slice_type == H264_CABAC_SLICE_P) ? 1 : pix_b_pred[mbt][1];
          for (int l = 0; l < 2; l++) {
            for (int k = 0; k < np; k++) {
              int x = (shape == 2) ? k * 2 : 0;
              int y = (shape == 1) ? k * 2 : 0;
              int w = (shape == 2) ? 2 : 4;
              int hh = (shape == 1) ? 2 : 4;
              int first8 = (shape == 2) ? k : (2 * k);
              if (!((pr[k] >> l) & 1)) {
                pix_set_motion(&ls_mbi_cur, l, x, y, w, hh, -1, 0, 0);
                continue;
              }
              int r = (int)((uint16_t)ls_mb_rec[H264_MBH_REF0 + first8] >> (8 * l)) & 0xFF;
              if (r >= ls_phdr.num_ref[l]) { err = H264_CABAC_ERR_REF; break; }
              int mx, my;
              int sh = (shape == 0) ? 0 : (shape == 1 ? (1 + k) : (3 + k));
              pix_pred_mv(mb_x, mb_y, mb_w, l, r, x, y, w, sh, &mx, &my);
              mx += *mvd++; my += *mvd++;
              pix_set_motion(&ls_mbi_cur, l, x, y, w, hh, r, mx, my);
            }
            if (err) break;
          }
          if (err) break;
        }
        if (t8) ls_mbi_cur.ff_mb_type |= FF_MB_TYPE_8x8DCT;

        /* Plan & execute MC using existing SIMD kernels */
        pix_part_t parts[16];
        int nparts = pix_plan_mc(parts);
        for (int p = 0; p < nparts; p++) {
          const pix_part_t *pt = &parts[p];
          int x0 = pt->x * 4, y0 = pt->y * 4, w = pt->w * 4, h = pt->h * 4;
          int cx0 = x0 >> 1, cy0 = y0 >> 1, cw_p = w >> 1, ch_p = h >> 1;
          int has_l0 = (pt->ref[0] >= 0), has_l1 = (pt->ref[1] >= 0);
          int wt = (ls_phdr.use_weight == 1) ||
                   (ls_phdr.use_weight == 2 && has_l0 && has_l1 &&
                    ls_phdr.implicit_weight[pt->ref[0]][pt->ref[1]] != 32);

          uint16_t *dy  = mb_y_dst  + y0 * H264_LS_STRIDE_Y + x0;
          uint16_t *dcb = mb_cb_dst + cy0 * H264_LS_STRIDE_C + cx0;
          uint16_t *dcr = mb_cr_dst + cy0 * H264_LS_STRIDE_C + cx0;

          ref_patch_t py0, pcb0, pcr0, py1, pcb1, pcr1;
          int smx0 = 0, smy0 = 0, cfx0 = 0, cfy0 = 0;
          int smx1 = 0, smy1 = 0, cfx1 = 0, cfy1 = 0;

          if (has_l0) {
            int mx = mb_x * 64 + x0 * 4 + pt->mv[0][0];
            int my = mb_y * 64 + y0 * 4 + pt->mv[0][1];
            int fmx = mx >> 2, fmy = my >> 2;
            smx0 = mx & 3; smy0 = my & 3;
            int pad_r = smx0 ? 3 : 0, pad_b = smy0 ? 3 : 0;
            int pad_l = smx0 ? 2 : 0, pad_t = smy0 ? 2 : 0;
            int cmx = mx >> 3, cmy = my >> 3;
            cfx0 = mx & 7; cfy0 = my & 7;
            if (g_bd_shift == 0) {
              start_fetch_patch_u8(&py0, (uint8_t *)&ls_ref_dma_y[0][0][0], sizeof(ls_ref_dma_y[0]),
                                   &ls_ref_y[0][0][0], H264_REF_Y_STRIDE,
                                   ls_get_lst_y[0], TAG_REF_Y0,
                                   ls_phdr.ref_ea[0][pt->ref[0]][0], ls_phdr.ref_ls[0],
                                   pw, ph, fmx - pad_l, fmy - pad_t, w + pad_l + pad_r, h + pad_t + pad_b,
                                   pad_l, pad_t);
              start_fetch_patch_u8(&pcb0, (uint8_t *)&ls_ref_dma_c[0][0][0][0], sizeof(ls_ref_dma_c[0][0]),
                                   &ls_ref_c[0][0][0][0], H264_REF_C_STRIDE,
                                   ls_get_lst_c[0][0], TAG_REF_C0,
                                   ls_phdr.ref_ea[0][pt->ref[0]][1], ls_phdr.ref_ls[1],
                                   cw, ch, cmx, cmy, cw_p + (cfx0 ? 1 : 0), ch_p + (cfy0 ? 1 : 0), 0, 0);
              start_fetch_patch_u8(&pcr0, (uint8_t *)&ls_ref_dma_c[0][1][0][0], sizeof(ls_ref_dma_c[0][1]),
                                   &ls_ref_c[0][1][0][0], H264_REF_C_STRIDE,
                                   ls_get_lst_c[0][1], TAG_REF_C0,
                                   ls_phdr.ref_ea[0][pt->ref[0]][2], ls_phdr.ref_ls[1],
                                   cw, ch, cmx, cmy, cw_p + (cfx0 ? 1 : 0), ch_p + (cfy0 ? 1 : 0), 0, 0);
            } else {
              start_fetch_patch_u16(&py0, &ls_ref_dma_y[0][0][0], &ls_ref_y[0][0][0], H264_REF_Y_STRIDE,
                                    ls_get_lst_y[0], TAG_REF_Y0,
                                    ls_phdr.ref_ea[0][pt->ref[0]][0], ls_phdr.ref_ls[0],
                                    pw, ph, fmx - pad_l, fmy - pad_t, w + pad_l + pad_r, h + pad_t + pad_b,
                                    pad_l, pad_t);
              start_fetch_patch_u16(&pcb0, &ls_ref_dma_c[0][0][0][0], &ls_ref_c[0][0][0][0], H264_REF_C_STRIDE,
                                    ls_get_lst_c[0][0], TAG_REF_C0,
                                    ls_phdr.ref_ea[0][pt->ref[0]][1], ls_phdr.ref_ls[1],
                                    cw, ch, cmx, cmy, cw_p + (cfx0 ? 1 : 0), ch_p + (cfy0 ? 1 : 0), 0, 0);
              start_fetch_patch_u16(&pcr0, &ls_ref_dma_c[0][1][0][0], &ls_ref_c[0][1][0][0], H264_REF_C_STRIDE,
                                    ls_get_lst_c[0][1], TAG_REF_C0,
                                    ls_phdr.ref_ea[0][pt->ref[0]][2], ls_phdr.ref_ls[1],
                                    cw, ch, cmx, cmy, cw_p + (cfx0 ? 1 : 0), ch_p + (cfy0 ? 1 : 0), 0, 0);
            }
          }
          if (has_l1) {
            int mx = mb_x * 64 + x0 * 4 + pt->mv[1][0];
            int my = mb_y * 64 + y0 * 4 + pt->mv[1][1];
            int fmx = mx >> 2, fmy = my >> 2;
            smx1 = mx & 3; smy1 = my & 3;
            int pad_r = smx1 ? 3 : 0, pad_b = smy1 ? 3 : 0;
            int pad_l = smx1 ? 2 : 0, pad_t = smy1 ? 2 : 0;
            int cmx = mx >> 3, cmy = my >> 3;
            cfx1 = mx & 7; cfy1 = my & 7;
            if (g_bd_shift == 0) {
              start_fetch_patch_u8(&py1, (uint8_t *)&ls_ref_dma_y[1][0][0], sizeof(ls_ref_dma_y[1]),
                                   &ls_ref_y[1][0][0], H264_REF_Y_STRIDE,
                                   ls_get_lst_y[1], TAG_REF_Y1,
                                   ls_phdr.ref_ea[1][pt->ref[1]][0], ls_phdr.ref_ls[0],
                                   pw, ph, fmx - pad_l, fmy - pad_t, w + pad_l + pad_r, h + pad_t + pad_b,
                                   pad_l, pad_t);
              start_fetch_patch_u8(&pcb1, (uint8_t *)&ls_ref_dma_c[1][0][0][0], sizeof(ls_ref_dma_c[1][0]),
                                   &ls_ref_c[1][0][0][0], H264_REF_C_STRIDE,
                                   ls_get_lst_c[1][0], TAG_REF_C1,
                                   ls_phdr.ref_ea[1][pt->ref[1]][1], ls_phdr.ref_ls[1],
                                   cw, ch, cmx, cmy, cw_p + (cfx1 ? 1 : 0), ch_p + (cfy1 ? 1 : 0), 0, 0);
              start_fetch_patch_u8(&pcr1, (uint8_t *)&ls_ref_dma_c[1][1][0][0], sizeof(ls_ref_dma_c[1][1]),
                                   &ls_ref_c[1][1][0][0], H264_REF_C_STRIDE,
                                   ls_get_lst_c[1][1], TAG_REF_C1,
                                   ls_phdr.ref_ea[1][pt->ref[1]][2], ls_phdr.ref_ls[1],
                                   cw, ch, cmx, cmy, cw_p + (cfx1 ? 1 : 0), ch_p + (cfy1 ? 1 : 0), 0, 0);
            } else {
              start_fetch_patch_u16(&py1, &ls_ref_dma_y[1][0][0], &ls_ref_y[1][0][0], H264_REF_Y_STRIDE,
                                    ls_get_lst_y[1], TAG_REF_Y1,
                                    ls_phdr.ref_ea[1][pt->ref[1]][0], ls_phdr.ref_ls[0],
                                    pw, ph, fmx - pad_l, fmy - pad_t, w + pad_l + pad_r, h + pad_t + pad_b,
                                    pad_l, pad_t);
              start_fetch_patch_u16(&pcb1, &ls_ref_dma_c[1][0][0][0], &ls_ref_c[1][0][0][0], H264_REF_C_STRIDE,
                                    ls_get_lst_c[1][0], TAG_REF_C1,
                                    ls_phdr.ref_ea[1][pt->ref[1]][1], ls_phdr.ref_ls[1],
                                    cw, ch, cmx, cmy, cw_p + (cfx1 ? 1 : 0), ch_p + (cfy1 ? 1 : 0), 0, 0);
              start_fetch_patch_u16(&pcr1, &ls_ref_dma_c[1][1][0][0], &ls_ref_c[1][1][0][0], H264_REF_C_STRIDE,
                                    ls_get_lst_c[1][1], TAG_REF_C1,
                                    ls_phdr.ref_ea[1][pt->ref[1]][2], ls_phdr.ref_ls[1],
                                    cw, ch, cmx, cmy, cw_p + (cfx1 ? 1 : 0), ch_p + (cfy1 ? 1 : 0), 0, 0);
            }
          }

          if (has_l0) {
            if (py0.tag >= 0) { spu_dma_wait((uint32_t)py0.tag); pix_finish_patch_u8(&py0); }
            mc_luma_qpel(dy, H264_LS_STRIDE_Y, py0.src, py0.stride, &ls_hv_tmp[0][0], w, h, smx0, smy0);
            if (pcb0.tag >= 0 || pcr0.tag >= 0) {
              spu_dma_wait(TAG_REF_C0);
              pix_finish_patch_u8(&pcb0);
              pix_finish_patch_u8(&pcr0);
            }
            mc_chroma_epel(dcb, H264_LS_STRIDE_C, pcb0.src, pcb0.stride, cw_p, ch_p, cfx0, cfy0);
            mc_chroma_epel(dcr, H264_LS_STRIDE_C, pcr0.src, pcr0.stride, cw_p, ch_p, cfx0, cfy0);
          }
          if (has_l1) {
            uint16_t *ty  = has_l0 ? &ls_tmp_y[0][0]  : dy;
            uint16_t *tcb = has_l0 ? &ls_tmp_cb[0][0] : dcb;
            uint16_t *tcr = has_l0 ? &ls_tmp_cr[0][0] : dcr;
            int tys = has_l0 ? 16 : H264_LS_STRIDE_Y;
            int tcs = has_l0 ? 8  : H264_LS_STRIDE_C;
            if (py1.tag >= 0) { spu_dma_wait((uint32_t)py1.tag); pix_finish_patch_u8(&py1); }
            mc_luma_qpel(ty, tys, py1.src, py1.stride, &ls_hv_tmp[0][0], w, h, smx1, smy1);
            if (pcb1.tag >= 0 || pcr1.tag >= 0) {
              spu_dma_wait(TAG_REF_C1);
              pix_finish_patch_u8(&pcb1);
              pix_finish_patch_u8(&pcr1);
            }
            mc_chroma_epel(tcb, tcs, pcb1.src, pcb1.stride, cw_p, ch_p, cfx1, cfy1);
            mc_chroma_epel(tcr, tcs, pcr1.src, pcr1.stride, cw_p, ch_p, cfx1, cfy1);

            if (has_l0) {
              if (wt && ls_phdr.use_weight == 2) {
                int w0 = ls_phdr.implicit_weight[pt->ref[0]][pt->ref[1]], w1 = 64 - w0;
                apply_biweight(dy,  H264_LS_STRIDE_Y, ty,  tys, w,    h,    5, w0, w1, 0);
                apply_biweight(dcb, H264_LS_STRIDE_C, tcb, tcs, cw_p, ch_p, 5, w0, w1, 0);
                apply_biweight(dcr, H264_LS_STRIDE_C, tcr, tcs, cw_p, ch_p, 5, w0, w1, 0);
              } else if (wt && ls_phdr.use_weight == 1) {
                apply_biweight(dy, H264_LS_STRIDE_Y, ty, tys, w, h,
                               ls_phdr.luma_log2_denom,
                               ls_phdr.luma_weight[0][pt->ref[0]][0],
                               ls_phdr.luma_weight[1][pt->ref[1]][0],
                               ls_phdr.luma_weight[0][pt->ref[0]][1] + ls_phdr.luma_weight[1][pt->ref[1]][1]);
                apply_biweight(dcb, H264_LS_STRIDE_C, tcb, tcs, cw_p, ch_p,
                               ls_phdr.chroma_log2_denom,
                               ls_phdr.chroma_weight[0][pt->ref[0]][0][0],
                               ls_phdr.chroma_weight[1][pt->ref[1]][0][0],
                               ls_phdr.chroma_weight[0][pt->ref[0]][0][1] + ls_phdr.chroma_weight[1][pt->ref[1]][0][1]);
                apply_biweight(dcr, H264_LS_STRIDE_C, tcr, tcs, cw_p, ch_p,
                               ls_phdr.chroma_log2_denom,
                               ls_phdr.chroma_weight[0][pt->ref[0]][1][0],
                               ls_phdr.chroma_weight[1][pt->ref[1]][1][0],
                               ls_phdr.chroma_weight[0][pt->ref[0]][1][1] + ls_phdr.chroma_weight[1][pt->ref[1]][1][1]);
              } else {
                l2_avg_u16(dy,  H264_LS_STRIDE_Y, dy,  H264_LS_STRIDE_Y, ty,  tys, w,    h);
                l2_avg_u16(dcb, H264_LS_STRIDE_C, dcb, H264_LS_STRIDE_C, tcb, tcs, cw_p, ch_p);
                l2_avg_u16(dcr, H264_LS_STRIDE_C, dcr, H264_LS_STRIDE_C, tcr, tcs, cw_p, ch_p);
              }
            }
          }
          if (wt && (has_l0 ^ has_l1) && ls_phdr.use_weight == 1) {
            int l = has_l1 ? 1 : 0, r = has_l1 ? pt->ref[1] : pt->ref[0];
            apply_weight1(dy, H264_LS_STRIDE_Y, w, h,
                          ls_phdr.luma_log2_denom,
                          ls_phdr.luma_weight[l][r][0],
                          ls_phdr.luma_weight[l][r][1]);
            if (ls_phdr.use_weight_chroma) {
              apply_weight1(dcb, H264_LS_STRIDE_C, cw_p, ch_p,
                            ls_phdr.chroma_log2_denom,
                            ls_phdr.chroma_weight[l][r][0][0],
                            ls_phdr.chroma_weight[l][r][0][1]);
              apply_weight1(dcr, H264_LS_STRIDE_C, cw_p, ch_p,
                            ls_phdr.chroma_log2_denom,
                            ls_phdr.chroma_weight[l][r][1][0],
                            ls_phdr.chroma_weight[l][r][1][1]);
            }
          }
        }

        /* Inter residual */
        for (int b8 = 0; b8 < 4; b8++) {
          if (!((cbp >> b8) & 1)) continue;
          int bx8 = (b8 & 1) * 8, by8 = (b8 >> 1) * 8;
          if (t8) {
            if (blk.luma8[b8])
              pix_resid8_add(mb_y_dst + by8 * H264_LS_STRIDE_Y + bx8, H264_LS_STRIDE_Y, blk.luma8[b8], 0, qp);
          } else {
            for (int i = 0; i < 4; i++) {
              int bi = b8 * 4 + i;
              if (blk.luma4[bi]) {
                int bx = bx8 + (i & 1) * 4, by = by8 + (i >> 1) * 4;
                pix_resid4_add(mb_y_dst + by * H264_LS_STRIDE_Y + bx, H264_LS_STRIDE_Y, blk.luma4[bi], 3, qp, 0, 0);
              }
            }
          }
        }
        for (int comp = 0; comp < 2; comp++) {
          int qpc = ls_phdr.chroma_qp_table[comp][qp];
          int32_t dc[4] = { 0, 0, 0, 0 };
          uint16_t *dst = comp ? mb_cr_dst : mb_cb_dst;
          if (blk.cdc[comp])
            pix_chroma_dc_10(dc, blk.cdc[comp], comp, 0, qpc);
          for (int i = 0; i < 4; i++) {
            if (blk.cac[comp][i] || dc[i])
              pix_resid4_add(dst + ((i >> 1) * 4) * H264_LS_STRIDE_C + (i & 1) * 4,
                             H264_LS_STRIDE_C, blk.cac[comp][i], comp + 4, qpc, 1, dc[i]);
          }
        }
      }

      /* Save unfiltered right edge (for mb_x+1 intra) & bottom row (for mb_y+1 intra) */
      for (int r = 0; r < 16; r++) ls_left_y[r] = mb_y_dst[r * H264_LS_STRIDE_Y + 15];
      for (int r = 0; r < 8; r++) {
        ls_left_cb[r] = mb_cb_dst[r * H264_LS_STRIDE_C + 7];
        ls_left_cr[r] = mb_cr_dst[r * H264_LS_STRIDE_C + 7];
      }
      memcpy(&ls_unfilt_y[mb_x * 16], mb_y_dst + 15 * H264_LS_STRIDE_Y, 32u);
      memcpy(&ls_unfilt_cb[mb_x * 8], mb_cb_dst + 7 * H264_LS_STRIDE_C, 16u);
      memcpy(&ls_unfilt_cr[mb_x * 8], mb_cr_dst + 7 * H264_LS_STRIDE_C, 16u);

      /* Prepare ls_deb buffers (col 8 is 16B-aligned) & run SIMD 10-bit deblocking */
      for (int r = 0; r < 16; r++) {
        const vec_ushort8 *sp = (const vec_ushort8 *)(mb_y_dst + r * H264_LS_STRIDE_Y);
        vec_ushort8 *dp = (vec_ushort8 *)&ls_deb_y[4 + r][8];
        dp[0] = sp[0];
        dp[1] = sp[1];
      }
      for (int r = 0; r < 8; r++) {
        *(vec_ushort8 *)&ls_deb_cb[4 + r][8] = *(const vec_ushort8 *)(mb_cb_dst + r * H264_LS_STRIDE_C);
        *(vec_ushort8 *)&ls_deb_cr[4 + r][8] = *(const vec_ushort8 *)(mb_cr_dst + r * H264_LS_STRIDE_C);
      }
      if (enable_dbk) {
        if (mb_x > 0) {
          for (int r = 0; r < 16; r++)
            memcpy(&ls_deb_y[4 + r][4], ls_deb_left_y[r], 8u);
          for (int r = 0; r < 8; r++) {
            memcpy(&ls_deb_cb[4 + r][4], ls_deb_left_cb[r], 8u);
            memcpy(&ls_deb_cr[4 + r][4], ls_deb_left_cr[r], 8u);
          }
        }
        if (mb_y > 0) {
          int cslot = mb_x & 1;
          spu_dma_wait(cslot ? PIX_TAG_DBK1 : PIX_TAG_DBK);
          top4_inf[cslot] = 0;
          if (g_bd_shift == 0) {
            const vec_uchar16 u_lo = { 0x80,0, 0x80,1, 0x80,2, 0x80,3, 0x80,4, 0x80,5, 0x80,6, 0x80,7 };
            const vec_uchar16 u_hi = { 0x80,8, 0x80,9, 0x80,10,0x80,11,0x80,12,0x80,13,0x80,14,0x80,15 };
            const vec_uchar16 cpat = (mb_x & 1) ? u_hi : u_lo;
            for (int r = 0; r < 4; r++) {
              vec_uchar16 vy = *(const vec_uchar16 *)(const void *)ls_top4_get8[cslot][r];
              vec_uchar16 vc = *(const vec_uchar16 *)(const void *)ls_top4_get8[cslot][4 + r];
              vec_uchar16 vr = *(const vec_uchar16 *)(const void *)ls_top4_get8[cslot][8 + r];
              vec_ushort8 *dy = (vec_ushort8 *)&ls_deb_y[r][8];
              dy[0] = (vec_ushort8)spu_shuffle(vy, vy, u_lo);
              dy[1] = (vec_ushort8)spu_shuffle(vy, vy, u_hi);
              *(vec_ushort8 *)&ls_deb_cb[r][8] = (vec_ushort8)spu_shuffle(vc, vc, cpat);
              *(vec_ushort8 *)&ls_deb_cr[r][8] = (vec_ushort8)spu_shuffle(vr, vr, cpat);
            }
          } else {
            const uint16_t *t4 = ls_top4_get[cslot];
            for (int r = 0; r < 4; r++) {
              const vec_ushort8 *sy = (const vec_ushort8 *)&t4[r * 16];
              vec_ushort8 *dy = (vec_ushort8 *)&ls_deb_y[r][8];
              dy[0] = sy[0];
              dy[1] = sy[1];
              *(vec_ushort8 *)&ls_deb_cb[r][8] = *(const vec_ushort8 *)&t4[64 + r * 8];
              *(vec_ushort8 *)&ls_deb_cr[r][8] = *(const vec_ushort8 *)&t4[96 + r * 8];
            }
          }
        }
        pix_deblock_mb(mb_x, mb_y);
        if (mb_x > 0) {
          /* Write finalized right 4 cols of mb_x-1 back into ls_prev_mb */
          for (int r = 0; r < 16; r++)
            memcpy(&ls_prev_mb.y[r][12], &ls_deb_y[4 + r][4], 8u);
          for (int r = 0; r < 8; r++) {
            memcpy(&ls_prev_mb.cb[r][4], &ls_deb_cb[4 + r][4], 8u);
            memcpy(&ls_prev_mb.cr[r][4], &ls_deb_cr[4 + r][4], 8u);
          }
        }
        for (int r = 0; r < 16; r++)
          memcpy(ls_deb_left_y[r], &ls_deb_y[4 + r][20], 8u);
        for (int r = 0; r < 8; r++) {
          memcpy(ls_deb_left_cb[r], &ls_deb_cb[4 + r][12], 8u);
          memcpy(ls_deb_left_cr[r], &ls_deb_cr[4 + r][12], 8u);
        }
      }

      /* Push finalized mb_x-1 into outbound batch */
      if (mb_x > 0) {
        pix_stage_push_prev(mb_y, mb_x - 1, &batch_x0, &batch_n, &out_buf, put_inflight, 0);
      }

      /* Store top-4 filtered rows for mb_x into the slot that mb_x will flush with */
      int slot_cur = batch_n;
      int buf_cur  = out_buf;
      if (mb_y > 0 && enable_dbk) {
        uint16_t *t4p = ls_top4_put[buf_cur][slot_cur];
        for (int r = 0; r < 4; r++) {
          const vec_ushort8 *sy = (const vec_ushort8 *)&ls_deb_y[r][8];
          vec_ushort8 *dy = (vec_ushort8 *)&t4p[r * 16];
          dy[0] = sy[0];
          dy[1] = sy[1];
          *(vec_ushort8 *)&t4p[64 + r * 8] = *(const vec_ushort8 *)&ls_deb_cb[r][8];
          *(vec_ushort8 *)&t4p[96 + r * 8] = *(const vec_ushort8 *)&ls_deb_cr[r][8];
        }
      }

      /* Record bottom neighbor info + optional colocated DPB fields */
      pix_mb_bot_t *bo = &ls_bot_out[buf_cur][slot_cur];
      for (int l = 0; l < 2; l++) {
        memcpy(bo->mv[l],    &ls_mbi_cur.mv[l][12], 16u);
        memcpy(bo->refid[l], &ls_mbi_cur.refid[l][12], 8u);
        memcpy(bo->ref[l],   &ls_mbi_cur.ref[l][12], 4u);
      }
      memcpy(bo->ipred, &ls_mbi_cur.ipred[12], 4u);
      bo->kind   = ls_mbi_cur.kind;
      bo->qp     = ls_mbi_cur.qp;
      bo->nz_bot = (uint8_t)((ls_mbi_cur.nz >> 12) & 0xFu);
      bo->pad    = 0;

      if (ls_phdr.write_col) {
        ls_col_mbt[buf_cur][slot_cur][0] = ls_mbi_cur.ff_mb_type;
        static const uint8_t b8_corner[4] = { 0, 3, 12, 15 };
        for (int l = 0; l < 2; l++) {
          int8_t rc[4];
          for (int b8 = 0; b8 < 4; b8++)
            rc[b8] = ls_mbi_cur.ref[l][b8_corner[b8]];
          memcpy(&ls_col_ref[buf_cur][l][slot_cur][0], rc, 4u);
          for (int r = 0; r < 4; r++)
            memcpy(&ls_col_mv[buf_cur][l][r][slot_cur * 8], &ls_mbi_cur.mv[l][r * 4][0], 16u);
        }
      }

      /* Stage current MB into ls_prev_mb */
      for (int r = 0; r < 16; r++) {
        const vec_ushort8 *sp = (const vec_ushort8 *)&ls_deb_y[4 + r][8];
        vec_ushort8 *dp = (vec_ushort8 *)ls_prev_mb.y[r];
        dp[0] = sp[0];
        dp[1] = sp[1];
      }
      for (int r = 0; r < 8; r++) {
        *(vec_ushort8 *)ls_prev_mb.cb[r] = *(const vec_ushort8 *)&ls_deb_cb[4 + r][8];
        *(vec_ushort8 *)ls_prev_mb.cr[r] = *(const vec_ushort8 *)&ls_deb_cr[4 + r][8];
      }

      ls_mbi_left = ls_mbi_cur;
    }

    prr_finish(&rr);
    if (top_meta_inf) spu_dma_wait(PIX_TAG_META);
    if (top4_inf[0])  spu_dma_wait(PIX_TAG_DBK);
    if (top4_inf[1])  spu_dma_wait(PIX_TAG_DBK1);
    if (err) {
      if (put_inflight[0]) spu_dma_wait(TAG_PUT0);
      if (put_inflight[1]) spu_dma_wait(TAG_PUT1);
      pix_signal_abort(j->rec_ea);
      return (uint32_t)err;
    }

    /* Flush final MB (mb_w - 1) and publish mb_w on BOTH row_prog slots */
    pix_stage_push_prev(mb_y, mb_w - 1, &batch_x0, &batch_n, &out_buf, put_inflight, 1);
    if (put_inflight[0]) spu_dma_wait(TAG_PUT0);
    if (put_inflight[1]) spu_dma_wait(TAG_PUT1);
  }
  return 0u;
}

#endif /* H264_SPU_PIX_H */
