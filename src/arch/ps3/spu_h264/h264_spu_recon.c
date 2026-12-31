/*
 * Cell SPU SIMD H.264 High 10 (10-bit 4:2:0 Progressive) Reconstruction Engine
 *
 * Executes Wavefront MB-row reconstruction across up to 6 Cell SPEs:
 *   - 6-tap H.264 QPel Luma MC (all 16 sub-pel positions, exact FFmpeg rounding)
 *   - Bilinear 1/8-pel Chroma MC
 *   - Default Put/Avg, Explicit Weight/Biweight, and Implicit Biweight
 *   - All Intra4x4 (0..8 + DC edge), Intra8x8 (0..8 + 1-2-1 lowpass),
 *     Intra16x16 (0..3 + DC edge), Chroma 8x8 (0..3 + DC edge), and I_PCM
 *   - 4x4 & 8x8 IDCT Add & DC-only Add directly in Local Store
 *
 * Compiles both as Cell SPU code (with SIMD hot kernels + MFC DMA lists)
 * and as portable C (for bit-exact host x86 verification against FFmpeg).
 *
 * Copyright (C) 2026 HEVC-PS3 Project
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 3 of the License, or
 * (at your option) any later version.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __SPU__
#include <spu_intrinsics.h>
#include <spu_mfcio.h>
#include "../spu_hevc/spu_dma.h"
#endif

#include "h264_spu_job.h"

/* ---------- Local Store Arenas ---------- */

#define H264_LS_STRIDE_Y  40   /* uint16_t: [0]=left, [1..16]=MB, [17..32]=top-right */
#define H264_LS_STRIDE_C  16   /* uint16_t: [0]=left, [1..8]=MB */
#define H264_REC_CHUNK    8192u
#define H264_REF_Y_STRIDE 32   /* uint16_t (64 bytes): up to 21 samples + DMA align */
#define H264_REF_C_STRIDE 16   /* uint16_t (32 bytes): up to 9 samples + DMA align */
#define H264_MAX_MB_H     128
#define H264_OUT_BATCH    4

static inline int32_t h264_clamp(int32_t v, int32_t lo, int32_t hi)
{
  return v < lo ? lo : (v > hi ? hi : v);
}

static inline uint16_t h264_clip10(int32_t v)
{
  if (v < 0) return 0;
  if (v > 1023) return 1023;
  return (uint16_t)v;
}

static inline uint16_t h264_clip_bd(int32_t v, int32_t max_px)
{
  if (v < 0) return 0;
  if (v > max_px) return (uint16_t)max_px;
  return (uint16_t)v;
}

#ifdef __SPU__

static h264_spu_recon_hdr_t ls_hdr __attribute__((aligned(128)));
static h264_spu_row_entry_t ls_row_tab[H264_MAX_MB_H] __attribute__((aligned(128)));

/* Shared scratch arenas (pack aliases rec_buf to keep total LS tiny) */
uint8_t h264_spu_rec_buf[2][H264_REC_CHUNK] __attribute__((aligned(128)));

static uint16_t ls_y[17][H264_LS_STRIDE_Y] __attribute__((aligned(16)));
static uint16_t ls_cb[9][H264_LS_STRIDE_C] __attribute__((aligned(16)));
static uint16_t ls_cr[9][H264_LS_STRIDE_C] __attribute__((aligned(16)));

static uint16_t ls_tmp_y[16][16] __attribute__((aligned(16)));
static uint16_t ls_tmp_cb[8][8]  __attribute__((aligned(16)));
static uint16_t ls_tmp_cr[8][8]  __attribute__((aligned(16)));

static uint16_t ls_ref_y[22][H264_REF_Y_STRIDE] __attribute__((aligned(16)));
static uint16_t ls_ref_c[2][10][H264_REF_C_STRIDE] __attribute__((aligned(16)));
static uint8_t  ls_dma_tmp[2][24 * 80] __attribute__((aligned(16)));
static mfc_list_element_t ls_get_lst[32] __attribute__((aligned(16)));
static mfc_list_element_t ls_put_lst[2][H264_OUT_BATCH][32] __attribute__((aligned(16)));

typedef struct h264_out_mb {
  uint16_t y[16][16];
  uint16_t cb[8][8];
  uint16_t cr[8][8];
} __attribute__((aligned(16))) h264_out_mb_t;

static h264_out_mb_t ls_out[2][H264_OUT_BATCH] __attribute__((aligned(128)));
static uint32_t ls_prog_line[2][32] __attribute__((aligned(128)));
static uint32_t ls_prog_rd[32] __attribute__((aligned(128)));

static uint16_t ls_left_y[16] __attribute__((aligned(16)));
static uint16_t ls_left_cb[8] __attribute__((aligned(16)));
static uint16_t ls_left_cr[8] __attribute__((aligned(16)));
static uint16_t ls_top_scr[64] __attribute__((aligned(16)));

static int16_t  ls_hv_tmp[21][16] __attribute__((aligned(16)));
static int32_t  ls_idct_tmp[64] __attribute__((aligned(16)));
static int32_t  ls_coeff_buf[64] __attribute__((aligned(16)));

/* ---------- SPU DMA Helpers ---------- */

#define TAG_REC0  1
#define TAG_REC1  2
#define TAG_REF   3
#define TAG_PUT0  4
#define TAG_PUT1  5
#define TAG_TOP   6
#define TAG_PROG  7

/* Fetch a rectangular uint16_t patch [rx0..rx0+rw-1] x [ry0..ry0+rh-1] clamped to [0..pw-1]x[0..ph-1] */
static void fetch_patch_u16(uint16_t *dst, int dst_stride,
                            uint64_t plane_ea, int32_t plane_ls,
                            int pw, int ph, int rx0, int ry0, int rw, int rh)
{
  const int rx1 = rx0 + rw - 1;
  const int ry1 = ry0 + rh - 1;

  if (rx0 >= 0 && ry0 >= 0 && rx1 < pw && ry1 < ph) {
    /* Fast path: strictly inside visible frame -> single mfc_getl with 16B aligned rows */
    int byte_x0 = rx0 * 2;
    int byte_x1 = (rx1 + 1) * 2;
    int al_x0   = byte_x0 & ~15;
    int al_x1   = (byte_x1 + 15) & ~15;
    uint32_t row_bytes = (uint32_t)(al_x1 - al_x0);
    int skip_px = (byte_x0 - al_x0) >> 1;

    uint64_t row_ea0 = plane_ea + (int64_t)ry0 * plane_ls + (uint32_t)al_x0;

    /* mfc_getl packs rows contiguously by row_bytes, so stage via ls_dma_tmp[0] */
    if (((row_ea0 & 15u) == 0u) && ((plane_ls & 15) == 0) &&
        ((size_t)rh * (size_t)row_bytes <= sizeof(ls_dma_tmp[0]))) {
      for (int y = 0; y < rh; y++) {
        ls_get_lst[y].notify = 0;
        ls_get_lst[y].size   = row_bytes;
        ls_get_lst[y].eal    = (uint32_t)(row_ea0 + (int64_t)y * plane_ls);
      }
      mfc_getl(ls_dma_tmp[0], row_ea0, ls_get_lst, (uint32_t)rh * sizeof(mfc_list_element_t), TAG_REF, 0, 0);
      spu_dma_wait(TAG_REF);
      for (int y = 0; y < rh; y++) {
        const uint16_t *sp = (const uint16_t *)(const void *)(ls_dma_tmp[0] + y * (int)row_bytes) + skip_px;
        memcpy(dst + y * dst_stride, sp, (size_t)rw * 2u);
      }
      return;
    }
  }

  /* Edge-clamped path: fetch clamped span once per unique clamped row */
  int cx0 = h264_clamp(rx0, 0, pw - 1);
  int cx1 = h264_clamp(rx1, 0, pw - 1);
  int cw  = cx1 - cx0 + 1;
  int byte_x0 = cx0 * 2;
  int byte_x1 = (cx1 + 1) * 2;
  int al_x0   = byte_x0 & ~15;
  int al_x1   = (byte_x1 + 15) & ~15;
  uint32_t row_bytes = (uint32_t)(al_x1 - al_x0);
  int skip_px = (byte_x0 - al_x0) >> 1;

  for (int y = 0; y < rh; y++) {
    int cy = h264_clamp(ry0 + y, 0, ph - 1);
    if (y > 0 && cy == h264_clamp(ry0 + y - 1, 0, ph - 1)) {
      memcpy(dst + y * dst_stride, dst + (y - 1) * dst_stride, (size_t)rw * 2u);
      continue;
    }
    uint64_t ea = plane_ea + (int64_t)cy * plane_ls + (uint32_t)al_x0;
    uint8_t *raw = spu_dma_get_unaligned(ls_dma_tmp[0], ea, (uint32_t)(byte_x1 - al_x0), TAG_REF);
    const uint16_t *sp = (const uint16_t *)(const void *)(raw + (byte_x0 - al_x0));
    (void)row_bytes;
    (void)skip_px;
    (void)cw;
    uint16_t *dp = dst + y * dst_stride;
    for (int x = 0; x < rw; x++) {
      int cx = h264_clamp(rx0 + x, 0, pw - 1) - cx0;
      dp[x] = sp[cx];
    }
  }
}

/* Streaming record reader over main memory row slice */
typedef struct rec_reader {
  uint64_t base_ea;
  uint32_t total;
  uint32_t loaded_off[2];
  uint32_t loaded_len[2];
  uint32_t cur_slot;
  uint32_t cur_pos;
  uint8_t  inflight[2];
} rec_reader_t;

static void rr_start_load(rec_reader_t *rr, uint32_t slot, uint32_t off)
{
  if (off >= rr->total) {
    rr->inflight[slot] = 0;
    rr->loaded_len[slot] = 0;
    return;
  }
  uint32_t al_off = off & ~15u;
  uint32_t rem = rr->total - al_off;
  if (rem > H264_REC_CHUNK) rem = H264_REC_CHUNK;
  uint32_t sz = (rem + 15u) & ~15u;
  if (sz > H264_REC_CHUNK) sz = H264_REC_CHUNK;
  uint64_t ea = rr->base_ea + al_off;
  mfc_get(h264_spu_rec_buf[slot], ea, sz, slot ? TAG_REC1 : TAG_REC0, 0, 0);
  rr->loaded_off[slot] = al_off;
  rr->loaded_len[slot] = rem;
  rr->inflight[slot]   = 1;
}

static void rr_init(rec_reader_t *rr, uint64_t row_ea, uint32_t row_bytes)
{
  uint32_t al_base = (uint32_t)(row_ea & 15u);
  rr->base_ea  = row_ea - al_base;
  rr->total    = al_base + row_bytes;
  rr->cur_slot = 0;
  rr->cur_pos  = al_base;
  rr->inflight[0] = rr->inflight[1] = 0;
  rr->loaded_off[0] = rr->loaded_off[1] = 0;
  rr->loaded_len[0] = rr->loaded_len[1] = 0;
  rr_start_load(rr, 0, 0);
  if (rr->total > H264_REC_CHUNK)
    rr_start_load(rr, 1, H264_REC_CHUNK);
}

static void rr_read(rec_reader_t *rr, void *dst, uint32_t n)
{
  uint8_t *out = (uint8_t *)dst;
  while (n > 0) {
    uint32_t s = rr->cur_slot;
    uint32_t end = rr->loaded_off[s] + rr->loaded_len[s];
    if (rr->cur_pos >= end) {
      uint32_t next_s = s ^ 1u;
      if (!rr->inflight[next_s] && rr->loaded_off[next_s] + rr->loaded_len[next_s] <= rr->cur_pos) {
        rr_start_load(rr, next_s, rr->cur_pos);
      }
      rr->cur_slot = next_s;
      s = next_s;
    }
    if (rr->inflight[s]) {
      spu_dma_wait(s ? TAG_REC1 : TAG_REC0);
      rr->inflight[s] = 0;
      uint32_t prefetch_off = rr->loaded_off[s] + H264_REC_CHUNK;
      if (prefetch_off < rr->total && !rr->inflight[s ^ 1u])
        rr_start_load(rr, s ^ 1u, prefetch_off);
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

static void rr_finish(rec_reader_t *rr)
{
  if (rr->inflight[0]) spu_dma_wait(TAG_REC0);
  if (rr->inflight[1]) spu_dma_wait(TAG_REC1);
}

static void wait_row_prog(uint64_t row_prog_ea, int prev_row, uint32_t need, uint32_t mb_w)
{
  uint64_t ea = row_prog_ea + (uint64_t)prev_row * 128u;
  uint32_t b = (need + 3u) >> 2;
  uint32_t even_k = (b - 1u) & ~1u;
  uint32_t even_req = (even_k + 1u) * 4u;
  if (even_req > mb_w) even_req = mb_w;
  uint32_t odd_req = 0u;
  if (b >= 2u) {
    uint32_t odd_k = ((b - 2u) & ~1u) + 1u;
    odd_req = (odd_k + 1u) * 4u;
    if (odd_req > mb_w) odd_req = mb_w;
  }
  for (;;) {
    spu_dma_get_sync(ls_prog_rd, ea, 32, TAG_PROG);
    if (ls_prog_rd[0] >= even_req && ls_prog_rd[4] >= odd_req)
      return;
    uint32_t s = (uint32_t)spu_readch(SPU_RdDec);
    while ((s - (uint32_t)spu_readch(SPU_RdDec)) < 80u)
      ;
  }
}

static void publish_row_prog(uint64_t row_prog_ea, int row, uint32_t val, int buf_idx, uint32_t put_tag)
{
  uint64_t ea = row_prog_ea + (uint64_t)row * 128u + (uint64_t)buf_idx * 16u;
  ls_prog_line[buf_idx][0] = val;
  ls_prog_line[buf_idx][1] = 0;
  ls_prog_line[buf_idx][2] = 0;
  ls_prog_line[buf_idx][3] = 0;
  /* Fenced put ensures prior pixel PUTs on put_tag land before this slot's progress advances */
  mfc_putf(ls_prog_line[buf_idx], ea, 16, put_tag, 0, 0);
}

static void flush_out_batch(const h264_spu_job_t *j, int mb_y, int x_start, int count,
                            int buf_idx, int *put_inflight)
{
  if (count <= 0)
    return;
  uint32_t tag = buf_idx ? TAG_PUT1 : TAG_PUT0;
  if (*put_inflight)
    spu_dma_wait(tag);

  uint64_t y_ea0  = j->data_ea[0] + (int64_t)(mb_y * 16) * j->linesize[0] + (uint32_t)(x_start * 32);
  uint64_t cb_ea0 = j->data_ea[1] + (int64_t)(mb_y * 8)  * j->linesize[1] + (uint32_t)(x_start * 16);
  uint64_t cr_ea0 = j->data_ea[2] + (int64_t)(mb_y * 8)  * j->linesize[2] + (uint32_t)(x_start * 16);

  for (int m = 0; m < count; m++) {
    mfc_list_element_t *ly = &ls_put_lst[buf_idx][m][0];
    mfc_list_element_t *lc = &ls_put_lst[buf_idx][m][16];
    mfc_list_element_t *lr = &ls_put_lst[buf_idx][m][24];
    for (int r = 0; r < 16; r++) {
      ly[r].notify = 0;
      ly[r].size   = 32u;
      ly[r].eal    = (uint32_t)(y_ea0 + (uint32_t)m * 32u + (int64_t)r * j->linesize[0]);
    }
    mfc_putl(ls_out[buf_idx][m].y, y_ea0 + (uint32_t)m * 32u,
             ly, 16u * sizeof(mfc_list_element_t), tag, 0, 0);

    for (int r = 0; r < 8; r++) {
      lc[r].notify = 0;
      lc[r].size   = 16u;
      lc[r].eal    = (uint32_t)(cb_ea0 + (uint32_t)m * 16u + (int64_t)r * j->linesize[1]);
    }
    mfc_putl(ls_out[buf_idx][m].cb, cb_ea0 + (uint32_t)m * 16u,
             lc, 8u * sizeof(mfc_list_element_t), tag, 0, 0);

    for (int r = 0; r < 8; r++) {
      lr[r].notify = 0;
      lr[r].size   = 16u;
      lr[r].eal    = (uint32_t)(cr_ea0 + (uint32_t)m * 16u + (int64_t)r * j->linesize[2]);
    }
    mfc_putl(ls_out[buf_idx][m].cr, cr_ea0 + (uint32_t)m * 16u,
             lr, 8u * sizeof(mfc_list_element_t), tag, 0, 0);
  }
  publish_row_prog(j->row_prog_ea, mb_y, (uint32_t)(x_start + count), buf_idx, tag);
  *put_inflight = 1;
}

#else /* Host C test mode */

typedef struct rec_reader {
  const uint8_t *ptr;
  uint32_t pos;
  uint32_t total;
} rec_reader_t;

static void rr_read(rec_reader_t *rr, void *dst, uint32_t n)
{
  memcpy(dst, rr->ptr + rr->pos, n);
  rr->pos += n;
}

#endif /* __SPU__ */

/* ---------- 6-tap H.264 QPel Luma MC (bit-exact FFmpeg 10-bit) ---------- */

static inline int32_t tap6_i32(int32_t sB, int32_t sA, int32_t s0,
                               int32_t s1, int32_t s2, int32_t s3)
{
  return (s0 + s1) * 20 - (sA + s2) * 5 + (sB + s3);
}

static void qpel_h_put(uint16_t *dst, int dst_s, const uint16_t *src, int src_s, int w, int h)
{
#ifdef __SPU__
  if ((w & 3) == 0 && w >= 4) {
    const vec_int4 v20 = spu_splats(20);
    const vec_int4 v5  = spu_splats(5);
    const vec_int4 v16 = spu_splats(16);
    const vec_int4 vlo = spu_splats(0);
    const vec_int4 vhi = spu_splats(1023);
    (void)v20; (void)v5;
    for (int y = 0; y < h; y++) {
      const uint16_t *s = src + y * src_s;
      uint16_t *d = dst + y * dst_s;
      for (int x = 0; x < w; x += 4) {
        vec_int4 sB = { s[x - 2], s[x - 1], s[x + 0], s[x + 1] };
        vec_int4 sA = { s[x - 1], s[x + 0], s[x + 1], s[x + 2] };
        vec_int4 s0 = { s[x + 0], s[x + 1], s[x + 2], s[x + 3] };
        vec_int4 s1 = { s[x + 1], s[x + 2], s[x + 3], s[x + 4] };
        vec_int4 s2 = { s[x + 2], s[x + 3], s[x + 4], s[x + 5] };
        vec_int4 s3 = { s[x + 3], s[x + 4], s[x + 5], s[x + 6] };
        vec_int4 s23 = spu_add(s0, s1);
        vec_int4 s14 = spu_add(sA, s2);
        vec_int4 s05 = spu_add(sB, s3);
        vec_int4 t20 = spu_add(spu_sl(s23, 4), spu_sl(s23, 2));
        vec_int4 t5  = spu_add(spu_sl(s14, 2), s14);
        vec_int4 v   = spu_rlmaska(spu_add(spu_add(spu_sub(t20, t5), s05), v16), -5);
        v = spu_sel(v, vhi, spu_cmpgt(v, vhi));
        v = spu_sel(v, vlo, spu_cmpgt(vlo, v));
        d[x + 0] = (uint16_t)spu_extract(v, 0);
        d[x + 1] = (uint16_t)spu_extract(v, 1);
        d[x + 2] = (uint16_t)spu_extract(v, 2);
        d[x + 3] = (uint16_t)spu_extract(v, 3);
      }
    }
    return;
  }
#endif
  for (int y = 0; y < h; y++) {
    const uint16_t *s = src + y * src_s;
    uint16_t *d = dst + y * dst_s;
    for (int x = 0; x < w; x++) {
      d[x] = h264_clip10((tap6_i32(s[x - 2], s[x - 1], s[x], s[x + 1], s[x + 2], s[x + 3]) + 16) >> 5);
    }
  }
}

static void qpel_v_put(uint16_t *dst, int dst_s, const uint16_t *src, int src_s, int w, int h)
{
#ifdef __SPU__
  if ((w & 3) == 0 && w >= 4) {
    const vec_int4 v16 = spu_splats(16);
    const vec_int4 vlo = spu_splats(0);
    const vec_int4 vhi = spu_splats(1023);
    for (int y = 0; y < h; y++) {
      const uint16_t *s = src + y * src_s;
      uint16_t *d = dst + y * dst_s;
      for (int x = 0; x < w; x += 4) {
        vec_int4 sB = { s[x - 2*src_s], s[x + 1 - 2*src_s], s[x + 2 - 2*src_s], s[x + 3 - 2*src_s] };
        vec_int4 sA = { s[x - 1*src_s], s[x + 1 - 1*src_s], s[x + 2 - 1*src_s], s[x + 3 - 1*src_s] };
        vec_int4 s0 = { s[x + 0*src_s], s[x + 1 + 0*src_s], s[x + 2 + 0*src_s], s[x + 3 + 0*src_s] };
        vec_int4 s1 = { s[x + 1*src_s], s[x + 1 + 1*src_s], s[x + 2 + 1*src_s], s[x + 3 + 1*src_s] };
        vec_int4 s2 = { s[x + 2*src_s], s[x + 1 + 2*src_s], s[x + 2 + 2*src_s], s[x + 3 + 2*src_s] };
        vec_int4 s3 = { s[x + 3*src_s], s[x + 1 + 3*src_s], s[x + 2 + 3*src_s], s[x + 3 + 3*src_s] };
        vec_int4 s23 = spu_add(s0, s1);
        vec_int4 s14 = spu_add(sA, s2);
        vec_int4 s05 = spu_add(sB, s3);
        vec_int4 t20 = spu_add(spu_sl(s23, 4), spu_sl(s23, 2));
        vec_int4 t5  = spu_add(spu_sl(s14, 2), s14);
        vec_int4 v   = spu_rlmaska(spu_add(spu_add(spu_sub(t20, t5), s05), v16), -5);
        v = spu_sel(v, vhi, spu_cmpgt(v, vhi));
        v = spu_sel(v, vlo, spu_cmpgt(vlo, v));
        d[x + 0] = (uint16_t)spu_extract(v, 0);
        d[x + 1] = (uint16_t)spu_extract(v, 1);
        d[x + 2] = (uint16_t)spu_extract(v, 2);
        d[x + 3] = (uint16_t)spu_extract(v, 3);
      }
    }
    return;
  }
#endif
  for (int y = 0; y < h; y++) {
    const uint16_t *s = src + y * src_s;
    uint16_t *d = dst + y * dst_s;
    for (int x = 0; x < w; x++) {
      d[x] = h264_clip10((tap6_i32(s[x - 2 * src_s], s[x - src_s], s[x],
                                   s[x + src_s], s[x + 2 * src_s], s[x + 3 * src_s]) + 16) >> 5);
    }
  }
}

static void qpel_hv_put(uint16_t *dst, int dst_s, const uint16_t *src, int src_s,
                        int16_t *tmp, int w, int h)
{
  const int32_t pad = -10 * 1023;
  const uint16_t *s = src - 2 * src_s;
#ifdef __SPU__
  if ((w & 3) == 0 && w >= 4) {
    const vec_int4 vpad = spu_splats(pad);
    const vec_int4 v512 = spu_splats(512);
    const vec_int4 vlo  = spu_splats(0);
    const vec_int4 vhi  = spu_splats(1023);
    for (int y = 0; y < h + 5; y++) {
      int16_t *t = tmp + y * 16;
      for (int x = 0; x < w; x += 4) {
        vec_int4 sB = { s[x - 2], s[x - 1], s[x + 0], s[x + 1] };
        vec_int4 sA = { s[x - 1], s[x + 0], s[x + 1], s[x + 2] };
        vec_int4 s0 = { s[x + 0], s[x + 1], s[x + 2], s[x + 3] };
        vec_int4 s1 = { s[x + 1], s[x + 2], s[x + 3], s[x + 4] };
        vec_int4 s2 = { s[x + 2], s[x + 3], s[x + 4], s[x + 5] };
        vec_int4 s3 = { s[x + 3], s[x + 4], s[x + 5], s[x + 6] };
        vec_int4 s23 = spu_add(s0, s1);
        vec_int4 s14 = spu_add(sA, s2);
        vec_int4 s05 = spu_add(sB, s3);
        vec_int4 t20 = spu_add(spu_sl(s23, 4), spu_sl(s23, 2));
        vec_int4 t5  = spu_add(spu_sl(s14, 2), s14);
        vec_int4 v   = spu_add(spu_add(spu_sub(t20, t5), s05), vpad);
        t[x + 0] = (int16_t)spu_extract(v, 0);
        t[x + 1] = (int16_t)spu_extract(v, 1);
        t[x + 2] = (int16_t)spu_extract(v, 2);
        t[x + 3] = (int16_t)spu_extract(v, 3);
      }
      s += src_s;
    }
    for (int y = 0; y < h; y++) {
      const int16_t *t = tmp + (y + 2) * 16;
      uint16_t *d = dst + y * dst_s;
      for (int x = 0; x < w; x += 4) {
        vec_int4 rB = { t[x - 32], t[x - 31], t[x - 30], t[x - 29] };
        vec_int4 rA = { t[x - 16], t[x - 15], t[x - 14], t[x - 13] };
        vec_int4 r0 = { t[x +  0], t[x +  1], t[x +  2], t[x +  3] };
        vec_int4 r1 = { t[x + 16], t[x + 17], t[x + 18], t[x + 19] };
        vec_int4 r2 = { t[x + 32], t[x + 33], t[x + 34], t[x + 35] };
        vec_int4 r3 = { t[x + 48], t[x + 49], t[x + 50], t[x + 51] };
        vec_int4 tB = spu_sub(rB, vpad);
        vec_int4 tA = spu_sub(rA, vpad);
        vec_int4 t0 = spu_sub(r0, vpad);
        vec_int4 t1 = spu_sub(r1, vpad);
        vec_int4 t2 = spu_sub(r2, vpad);
        vec_int4 t3 = spu_sub(r3, vpad);
        vec_int4 s23 = spu_add(t0, t1);
        vec_int4 s14 = spu_add(tA, t2);
        vec_int4 s05 = spu_add(tB, t3);
        vec_int4 a20 = spu_add(spu_sl(s23, 4), spu_sl(s23, 2));
        vec_int4 a5  = spu_add(spu_sl(s14, 2), s14);
        vec_int4 v   = spu_rlmaska(spu_add(spu_add(spu_sub(a20, a5), s05), v512), -10);
        v = spu_sel(v, vhi, spu_cmpgt(v, vhi));
        v = spu_sel(v, vlo, spu_cmpgt(vlo, v));
        d[x + 0] = (uint16_t)spu_extract(v, 0);
        d[x + 1] = (uint16_t)spu_extract(v, 1);
        d[x + 2] = (uint16_t)spu_extract(v, 2);
        d[x + 3] = (uint16_t)spu_extract(v, 3);
      }
    }
    return;
  }
#endif
  for (int y = 0; y < h + 5; y++) {
    int16_t *t = tmp + y * 16;
    for (int x = 0; x < w; x++) {
      t[x] = (int16_t)(tap6_i32(s[x - 2], s[x - 1], s[x], s[x + 1], s[x + 2], s[x + 3]) + pad);
    }
    s += src_s;
  }
  for (int y = 0; y < h; y++) {
    const int16_t *t = tmp + (y + 2) * 16;
    uint16_t *d = dst + y * dst_s;
    for (int x = 0; x < w; x++) {
      int32_t v = tap6_i32(t[x - 32] - pad, t[x - 16] - pad, t[x] - pad,
                           t[x + 16] - pad, t[x + 32] - pad, t[x + 48] - pad);
      d[x] = h264_clip10((v + 512) >> 10);
    }
  }
}

static void l2_avg_u16(uint16_t *dst, int dst_s, const uint16_t *a, int a_s,
                       const uint16_t *b, int b_s, int w, int h)
{
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      dst[y * dst_s + x] = (uint16_t)((a[y * a_s + x] + b[y * b_s + x] + 1) >> 1);
    }
  }
}

/* src points at integer pixel (0,0) inside padded patch with 2-pixel margins all around */
static void mc_luma_qpel(uint16_t *dst, int dst_s, const uint16_t *src, int src_s,
                         int16_t *hv_tmp, int w, int h, int mx_sub, int my_sub)
{
  uint16_t h1[16 * 16];
  uint16_t h2[16 * 16];
  int xy = mx_sub + (my_sub << 2);

  switch (xy) {
    case 0: /* 00 */
      for (int y = 0; y < h; y++)
        memcpy(dst + y * dst_s, src + y * src_s, (size_t)w * 2u);
      break;
    case 1: /* 10 */
      qpel_h_put(h1, 16, src, src_s, w, h);
      l2_avg_u16(dst, dst_s, src, src_s, h1, 16, w, h);
      break;
    case 2: /* 20 */
      qpel_h_put(dst, dst_s, src, src_s, w, h);
      break;
    case 3: /* 30 */
      qpel_h_put(h1, 16, src, src_s, w, h);
      l2_avg_u16(dst, dst_s, src + 1, src_s, h1, 16, w, h);
      break;
    case 4: /* 01 */
      qpel_v_put(h1, 16, src, src_s, w, h);
      l2_avg_u16(dst, dst_s, src, src_s, h1, 16, w, h);
      break;
    case 5: /* 11 */
      qpel_h_put(h1, 16, src, src_s, w, h);
      qpel_v_put(h2, 16, src, src_s, w, h);
      l2_avg_u16(dst, dst_s, h1, 16, h2, 16, w, h);
      break;
    case 6: /* 21 */
      qpel_h_put(h1, 16, src, src_s, w, h);
      qpel_hv_put(h2, 16, src, src_s, hv_tmp, w, h);
      l2_avg_u16(dst, dst_s, h1, 16, h2, 16, w, h);
      break;
    case 7: /* 31 */
      qpel_h_put(h1, 16, src, src_s, w, h);
      qpel_v_put(h2, 16, src + 1, src_s, w, h);
      l2_avg_u16(dst, dst_s, h1, 16, h2, 16, w, h);
      break;
    case 8: /* 02 */
      qpel_v_put(dst, dst_s, src, src_s, w, h);
      break;
    case 9: /* 12 */
      qpel_v_put(h1, 16, src, src_s, w, h);
      qpel_hv_put(h2, 16, src, src_s, hv_tmp, w, h);
      l2_avg_u16(dst, dst_s, h1, 16, h2, 16, w, h);
      break;
    case 10: /* 22 */
      qpel_hv_put(dst, dst_s, src, src_s, hv_tmp, w, h);
      break;
    case 11: /* 32 */
      qpel_v_put(h1, 16, src + 1, src_s, w, h);
      qpel_hv_put(h2, 16, src, src_s, hv_tmp, w, h);
      l2_avg_u16(dst, dst_s, h1, 16, h2, 16, w, h);
      break;
    case 12: /* 03 */
      qpel_v_put(h1, 16, src, src_s, w, h);
      l2_avg_u16(dst, dst_s, src + src_s, src_s, h1, 16, w, h);
      break;
    case 13: /* 13 */
      qpel_h_put(h1, 16, src + src_s, src_s, w, h);
      qpel_v_put(h2, 16, src, src_s, w, h);
      l2_avg_u16(dst, dst_s, h1, 16, h2, 16, w, h);
      break;
    case 14: /* 23 */
      qpel_h_put(h1, 16, src + src_s, src_s, w, h);
      qpel_hv_put(h2, 16, src, src_s, hv_tmp, w, h);
      l2_avg_u16(dst, dst_s, h1, 16, h2, 16, w, h);
      break;
    case 15: /* 33 */
      qpel_h_put(h1, 16, src + src_s, src_s, w, h);
      qpel_v_put(h2, 16, src + 1, src_s, w, h);
      l2_avg_u16(dst, dst_s, h1, 16, h2, 16, w, h);
      break;
  }
}

static void mc_chroma_epel(uint16_t *dst, int dst_s, const uint16_t *src, int src_s,
                           int w, int h, int fx, int fy)
{
  const int32_t A = (8 - fx) * (8 - fy);
  const int32_t B = fx * (8 - fy);
  const int32_t C = (8 - fx) * fy;
  const int32_t D = fx * fy;

  if (B == 0 && C == 0 && D == 0) {
    for (int y = 0; y < h; y++)
      memcpy(dst + y * dst_s, src + y * src_s, (size_t)w * 2u);
    return;
  }

  for (int y = 0; y < h; y++) {
    const uint16_t *s0 = src + y * src_s;
    const uint16_t *s1 = s0 + src_s;
    uint16_t *d = dst + y * dst_s;
    for (int x = 0; x < w; x++) {
      int32_t v = A * s0[x] + B * s0[x + 1] + C * s1[x] + D * s1[x + 1];
      d[x] = (uint16_t)((v + 32) >> 6);
    }
  }
}

static void apply_weight1(uint16_t *dst, int dst_s, int w, int h,
                          int log2_denom, int weight, int offset)
{
  int32_t off = (int32_t)((uint32_t)offset << (log2_denom + 2));
  if (log2_denom)
    off += 1 << (log2_denom - 1);
  for (int y = 0; y < h; y++) {
    uint16_t *d = dst + y * dst_s;
    for (int x = 0; x < w; x++)
      d[x] = h264_clip10((d[x] * weight + off) >> log2_denom);
  }
}

static void apply_biweight(uint16_t *dst, int dst_s, const uint16_t *src, int src_s,
                           int w, int h, int log2_denom, int wd, int ws, int offset)
{
  int32_t off = (int32_t)(((uint32_t)(((uint32_t)offset << 2) + 1u) | 1u) << log2_denom);
  int sh = log2_denom + 1;
  for (int y = 0; y < h; y++) {
    uint16_t *d = dst + y * dst_s;
    const uint16_t *s = src + y * src_s;
    for (int x = 0; x < w; x++)
      d[x] = h264_clip10((s[x] * ws + d[x] * wd + off) >> sh);
  }
}

/* ---------- 4x4 & 8x8 Inverse Transforms (bit-exact FFmpeg 10-bit) ---------- */

static void h264_idct4_add(uint16_t *dst, int dst_s, const int32_t *in_blk)
{
  int32_t b[16];
  memcpy(b, in_blk, sizeof(b));
  b[0] += 32;

  for (int i = 0; i < 4; i++) {
    uint32_t z0 = (uint32_t)b[i +  0] + (uint32_t)b[i +  8];
    uint32_t z1 = (uint32_t)b[i +  0] - (uint32_t)b[i +  8];
    uint32_t z2 = (uint32_t)(b[i + 4] >> 1) - (uint32_t)b[i + 12];
    uint32_t z3 = (uint32_t)b[i +  4] + (uint32_t)(b[i + 12] >> 1);
    b[i +  0] = (int32_t)(z0 + z3);
    b[i +  4] = (int32_t)(z1 + z2);
    b[i +  8] = (int32_t)(z1 - z2);
    b[i + 12] = (int32_t)(z0 - z3);
  }
  for (int i = 0; i < 4; i++) {
    uint32_t z0 = (uint32_t)b[0 + 4*i] + (uint32_t)b[2 + 4*i];
    uint32_t z1 = (uint32_t)b[0 + 4*i] - (uint32_t)b[2 + 4*i];
    uint32_t z2 = (uint32_t)(b[1 + 4*i] >> 1) - (uint32_t)b[3 + 4*i];
    uint32_t z3 = (uint32_t)b[1 + 4*i] + (uint32_t)(b[3 + 4*i] >> 1);
    dst[i + 0*dst_s] = h264_clip10(dst[i + 0*dst_s] + ((int32_t)(z0 + z3) >> 6));
    dst[i + 1*dst_s] = h264_clip10(dst[i + 1*dst_s] + ((int32_t)(z1 + z2) >> 6));
    dst[i + 2*dst_s] = h264_clip10(dst[i + 2*dst_s] + ((int32_t)(z1 - z2) >> 6));
    dst[i + 3*dst_s] = h264_clip10(dst[i + 3*dst_s] + ((int32_t)(z0 - z3) >> 6));
  }
}

static void h264_idct4_dc_add(uint16_t *dst, int dst_s, int32_t dc_raw)
{
  int32_t dc = (dc_raw + 32) >> 6;
  for (int y = 0; y < 4; y++) {
    uint16_t *d = dst + y * dst_s;
    d[0] = h264_clip10(d[0] + dc);
    d[1] = h264_clip10(d[1] + dc);
    d[2] = h264_clip10(d[2] + dc);
    d[3] = h264_clip10(d[3] + dc);
  }
}

static void h264_idct8_add(uint16_t *dst, int dst_s, const int32_t *in_blk)
{
  int32_t b[64];
  memcpy(b, in_blk, sizeof(b));
  b[0] += 32;

  for (int i = 0; i < 8; i++) {
    uint32_t a0 = (uint32_t)b[i+ 0] + (uint32_t)b[i+32];
    uint32_t a2 = (uint32_t)b[i+ 0] - (uint32_t)b[i+32];
    uint32_t a4 = (uint32_t)(b[i+16] >> 1) - (uint32_t)b[i+48];
    uint32_t a6 = (uint32_t)(b[i+48] >> 1) + (uint32_t)b[i+16];
    uint32_t b0 = a0 + a6, b2 = a2 + a4, b4 = a2 - a4, b6 = a0 - a6;

    int32_t a1 = -b[i+24] + (uint32_t)b[i+40] - b[i+56] - (b[i+56] >> 1);
    int32_t a3 =  b[i+ 8] + (uint32_t)b[i+56] - b[i+24] - (b[i+24] >> 1);
    int32_t a5 = -b[i+ 8] + (uint32_t)b[i+56] + b[i+40] + (b[i+40] >> 1);
    int32_t a7 =  b[i+24] + (uint32_t)b[i+40] + b[i+ 8] + (b[i+ 8] >> 1);

    int32_t b1 = (a7 >> 2) + (uint32_t)a1;
    int32_t b3 = (uint32_t)a3 + (a5 >> 2);
    int32_t b5 = (a3 >> 2) - (uint32_t)a5;
    int32_t b7 = (uint32_t)a7 - (a1 >> 2);

    b[i+ 0] = (int32_t)(b0 + (uint32_t)b7);
    b[i+56] = (int32_t)(b0 - (uint32_t)b7);
    b[i+ 8] = (int32_t)(b2 + (uint32_t)b5);
    b[i+48] = (int32_t)(b2 - (uint32_t)b5);
    b[i+16] = (int32_t)(b4 + (uint32_t)b3);
    b[i+40] = (int32_t)(b4 - (uint32_t)b3);
    b[i+24] = (int32_t)(b6 + (uint32_t)b1);
    b[i+32] = (int32_t)(b6 - (uint32_t)b1);
  }
  for (int i = 0; i < 8; i++) {
    uint32_t a0 = (uint32_t)b[0+i*8] + (uint32_t)b[4+i*8];
    uint32_t a2 = (uint32_t)b[0+i*8] - (uint32_t)b[4+i*8];
    uint32_t a4 = (uint32_t)(b[2+i*8] >> 1) - (uint32_t)b[6+i*8];
    uint32_t a6 = (uint32_t)(b[6+i*8] >> 1) + (uint32_t)b[2+i*8];
    uint32_t b0 = a0 + a6, b2 = a2 + a4, b4 = a2 - a4, b6 = a0 - a6;

    int32_t a1 = -(uint32_t)b[3+i*8] + b[5+i*8] - b[7+i*8] - (b[7+i*8] >> 1);
    int32_t a3 =  (uint32_t)b[1+i*8] + b[7+i*8] - b[3+i*8] - (b[3+i*8] >> 1);
    int32_t a5 = -(uint32_t)b[1+i*8] + b[7+i*8] + b[5+i*8] + (b[5+i*8] >> 1);
    int32_t a7 =  (uint32_t)b[3+i*8] + b[5+i*8] + b[1+i*8] + (b[1+i*8] >> 1);

    uint32_t b1 = (uint32_t)(a7 >> 2) + (uint32_t)a1;
    uint32_t b3 = (uint32_t)a3 + (uint32_t)(a5 >> 2);
    uint32_t b5 = (uint32_t)(a3 >> 2) - (uint32_t)a5;
    uint32_t b7 = (uint32_t)a7 - (uint32_t)(a1 >> 2);

    dst[i + 0*dst_s] = h264_clip10(dst[i + 0*dst_s] + ((int32_t)(b0 + b7) >> 6));
    dst[i + 1*dst_s] = h264_clip10(dst[i + 1*dst_s] + ((int32_t)(b2 + b5) >> 6));
    dst[i + 2*dst_s] = h264_clip10(dst[i + 2*dst_s] + ((int32_t)(b4 + b3) >> 6));
    dst[i + 3*dst_s] = h264_clip10(dst[i + 3*dst_s] + ((int32_t)(b6 + b1) >> 6));
    dst[i + 4*dst_s] = h264_clip10(dst[i + 4*dst_s] + ((int32_t)(b6 - b1) >> 6));
    dst[i + 5*dst_s] = h264_clip10(dst[i + 5*dst_s] + ((int32_t)(b4 - b3) >> 6));
    dst[i + 6*dst_s] = h264_clip10(dst[i + 6*dst_s] + ((int32_t)(b2 - b5) >> 6));
    dst[i + 7*dst_s] = h264_clip10(dst[i + 7*dst_s] + ((int32_t)(b0 - b7) >> 6));
  }
}

static void h264_idct8_dc_add(uint16_t *dst, int dst_s, int32_t dc_raw)
{
  int32_t dc = (dc_raw + 32) >> 6;
  for (int y = 0; y < 8; y++) {
    uint16_t *d = dst + y * dst_s;
    for (int x = 0; x < 8; x++)
      d[x] = h264_clip10(d[x] + dc);
  }
}

/* ---------- H.264 10-bit Intra Prediction (bit-exact FFmpeg h264pred_template.c) ---------- */

#define P_SRC(x, y) src[(x) + (y) * stride]

static void h264_pred4x4(uint16_t *src, int stride, int mode, int tr_avail)
{
  switch (mode) {
    case 0: /* VERT */
      for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
          P_SRC(x, y) = P_SRC(x, -1);
      break;
    case 1: /* HOR */
      for (int y = 0; y < 4; y++) {
        uint16_t v = P_SRC(-1, y);
        for (int x = 0; x < 4; x++) P_SRC(x, y) = v;
      }
      break;
    case 2: { /* DC */
      int dc = (P_SRC(0,-1)+P_SRC(1,-1)+P_SRC(2,-1)+P_SRC(3,-1)
              + P_SRC(-1,0)+P_SRC(-1,1)+P_SRC(-1,2)+P_SRC(-1,3) + 4) >> 3;
      for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++) P_SRC(x, y) = (uint16_t)dc;
      break;
    }
    case 9: { /* LEFT_DC */
      int dc = (P_SRC(-1,0)+P_SRC(-1,1)+P_SRC(-1,2)+P_SRC(-1,3) + 2) >> 2;
      for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++) P_SRC(x, y) = (uint16_t)dc;
      break;
    }
    case 10: { /* TOP_DC */
      int dc = (P_SRC(0,-1)+P_SRC(1,-1)+P_SRC(2,-1)+P_SRC(3,-1) + 2) >> 2;
      for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++) P_SRC(x, y) = (uint16_t)dc;
      break;
    }
    case 11: /* DC_128 */
      for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++) P_SRC(x, y) = 512;
      break;
    case 3: { /* DIAG_DOWN_LEFT */
      int t0=P_SRC(0,-1), t1=P_SRC(1,-1), t2=P_SRC(2,-1), t3=P_SRC(3,-1);
      int t4=tr_avail?P_SRC(4,-1):t3, t5=tr_avail?P_SRC(5,-1):t3;
      int t6=tr_avail?P_SRC(6,-1):t3, t7=tr_avail?P_SRC(7,-1):t3;
      P_SRC(0,0) = (uint16_t)((t0+t2+2*t1+2)>>2);
      P_SRC(1,0)=P_SRC(0,1) = (uint16_t)((t1+t3+2*t2+2)>>2);
      P_SRC(2,0)=P_SRC(1,1)=P_SRC(0,2) = (uint16_t)((t2+t4+2*t3+2)>>2);
      P_SRC(3,0)=P_SRC(2,1)=P_SRC(1,2)=P_SRC(0,3) = (uint16_t)((t3+t5+2*t4+2)>>2);
      P_SRC(3,1)=P_SRC(2,2)=P_SRC(1,3) = (uint16_t)((t4+t6+2*t5+2)>>2);
      P_SRC(3,2)=P_SRC(2,3) = (uint16_t)((t5+t7+2*t6+2)>>2);
      P_SRC(3,3) = (uint16_t)((t6+3*t7+2)>>2);
      break;
    }
    case 4: { /* DIAG_DOWN_RIGHT */
      int lt=P_SRC(-1,-1), t0=P_SRC(0,-1), t1=P_SRC(1,-1), t2=P_SRC(2,-1), t3=P_SRC(3,-1);
      int l0=P_SRC(-1,0), l1=P_SRC(-1,1), l2=P_SRC(-1,2), l3=P_SRC(-1,3);
      P_SRC(0,3)=(uint16_t)((l3+2*l2+l1+2)>>2);
      P_SRC(0,2)=P_SRC(1,3)=(uint16_t)((l2+2*l1+l0+2)>>2);
      P_SRC(0,1)=P_SRC(1,2)=P_SRC(2,3)=(uint16_t)((l1+2*l0+lt+2)>>2);
      P_SRC(0,0)=P_SRC(1,1)=P_SRC(2,2)=P_SRC(3,3)=(uint16_t)((l0+2*lt+t0+2)>>2);
      P_SRC(1,0)=P_SRC(2,1)=P_SRC(3,2)=(uint16_t)((lt+2*t0+t1+2)>>2);
      P_SRC(2,0)=P_SRC(3,1)=(uint16_t)((t0+2*t1+t2+2)>>2);
      P_SRC(3,0)=(uint16_t)((t1+2*t2+t3+2)>>2);
      break;
    }
    case 5: { /* VERT_RIGHT */
      int lt=P_SRC(-1,-1), t0=P_SRC(0,-1), t1=P_SRC(1,-1), t2=P_SRC(2,-1), t3=P_SRC(3,-1);
      int l0=P_SRC(-1,0), l1=P_SRC(-1,1), l2=P_SRC(-1,2);
      P_SRC(0,0)=P_SRC(1,2)=(uint16_t)((lt+t0+1)>>1);
      P_SRC(1,0)=P_SRC(2,2)=(uint16_t)((t0+t1+1)>>1);
      P_SRC(2,0)=P_SRC(3,2)=(uint16_t)((t1+t2+1)>>1);
      P_SRC(3,0)=(uint16_t)((t2+t3+1)>>1);
      P_SRC(0,1)=P_SRC(1,3)=(uint16_t)((l0+2*lt+t0+2)>>2);
      P_SRC(1,1)=P_SRC(2,3)=(uint16_t)((lt+2*t0+t1+2)>>2);
      P_SRC(2,1)=P_SRC(3,3)=(uint16_t)((t0+2*t1+t2+2)>>2);
      P_SRC(3,1)=(uint16_t)((t1+2*t2+t3+2)>>2);
      P_SRC(0,2)=(uint16_t)((lt+2*l0+l1+2)>>2);
      P_SRC(0,3)=(uint16_t)((l0+2*l1+l2+2)>>2);
      break;
    }
    case 6: { /* HOR_DOWN */
      int lt=P_SRC(-1,-1), t0=P_SRC(0,-1), t1=P_SRC(1,-1), t2=P_SRC(2,-1);
      int l0=P_SRC(-1,0), l1=P_SRC(-1,1), l2=P_SRC(-1,2), l3=P_SRC(-1,3);
      P_SRC(0,0)=P_SRC(2,1)=(uint16_t)((lt+l0+1)>>1);
      P_SRC(1,0)=P_SRC(3,1)=(uint16_t)((l0+2*lt+t0+2)>>2);
      P_SRC(2,0)=(uint16_t)((lt+2*t0+t1+2)>>2);
      P_SRC(3,0)=(uint16_t)((t0+2*t1+t2+2)>>2);
      P_SRC(0,1)=P_SRC(2,2)=(uint16_t)((l0+l1+1)>>1);
      P_SRC(1,1)=P_SRC(3,2)=(uint16_t)((lt+2*l0+l1+2)>>2);
      P_SRC(0,2)=P_SRC(2,3)=(uint16_t)((l1+l2+1)>>1);
      P_SRC(1,2)=P_SRC(3,3)=(uint16_t)((l0+2*l1+l2+2)>>2);
      P_SRC(0,3)=(uint16_t)((l2+l3+1)>>1);
      P_SRC(1,3)=(uint16_t)((l1+2*l2+l3+2)>>2);
      break;
    }
    case 7: { /* VERT_LEFT */
      int t0=P_SRC(0,-1), t1=P_SRC(1,-1), t2=P_SRC(2,-1), t3=P_SRC(3,-1);
      int t4=tr_avail?P_SRC(4,-1):t3, t5=tr_avail?P_SRC(5,-1):t3, t6=tr_avail?P_SRC(6,-1):t3;
      P_SRC(0,0)=(uint16_t)((t0+t1+1)>>1);
      P_SRC(1,0)=P_SRC(0,2)=(uint16_t)((t1+t2+1)>>1);
      P_SRC(2,0)=P_SRC(1,2)=(uint16_t)((t2+t3+1)>>1);
      P_SRC(3,0)=P_SRC(2,2)=(uint16_t)((t3+t4+1)>>1);
      P_SRC(3,2)=(uint16_t)((t4+t5+1)>>1);
      P_SRC(0,1)=(uint16_t)((t0+2*t1+t2+2)>>2);
      P_SRC(1,1)=P_SRC(0,3)=(uint16_t)((t1+2*t2+t3+2)>>2);
      P_SRC(2,1)=P_SRC(1,3)=(uint16_t)((t2+2*t3+t4+2)>>2);
      P_SRC(3,1)=P_SRC(2,3)=(uint16_t)((t3+2*t4+t5+2)>>2);
      P_SRC(3,3)=(uint16_t)((t4+2*t5+t6+2)>>2);
      break;
    }
    case 8: { /* HOR_UP */
      int l0=P_SRC(-1,0), l1=P_SRC(-1,1), l2=P_SRC(-1,2), l3=P_SRC(-1,3);
      P_SRC(0,0)=(uint16_t)((l0+l1+1)>>1);
      P_SRC(1,0)=(uint16_t)((l0+2*l1+l2+2)>>2);
      P_SRC(2,0)=P_SRC(0,1)=(uint16_t)((l1+l2+1)>>1);
      P_SRC(3,0)=P_SRC(1,1)=(uint16_t)((l1+2*l2+l3+2)>>2);
      P_SRC(2,1)=P_SRC(0,2)=(uint16_t)((l2+l3+1)>>1);
      P_SRC(3,1)=P_SRC(1,2)=(uint16_t)((l2+2*l3+l3+2)>>2);
      P_SRC(3,2)=P_SRC(1,3)=P_SRC(0,3)=P_SRC(2,2)=P_SRC(2,3)=P_SRC(3,3)=(uint16_t)l3;
      break;
    }
  }
}

static void h264_pred8x8l(uint16_t *src, int stride, int mode, int has_tl, int has_tr)
{
  int l[8], t[16], lt;
  l[0] = ((has_tl ? P_SRC(-1,-1) : P_SRC(-1,0)) + 2*P_SRC(-1,0) + P_SRC(-1,1) + 2) >> 2;
  for (int y = 1; y <= 6; y++)
    l[y] = (P_SRC(-1,y-1) + 2*P_SRC(-1,y) + P_SRC(-1,y+1) + 2) >> 2;
  l[7] = (P_SRC(-1,6) + 3*P_SRC(-1,7) + 2) >> 2;

  t[0] = ((has_tl ? P_SRC(-1,-1) : P_SRC(0,-1)) + 2*P_SRC(0,-1) + P_SRC(1,-1) + 2) >> 2;
  for (int x = 1; x <= 6; x++)
    t[x] = (P_SRC(x-1,-1) + 2*P_SRC(x,-1) + P_SRC(x+1,-1) + 2) >> 2;
  t[7] = ((has_tr ? P_SRC(8,-1) : P_SRC(7,-1)) + 2*P_SRC(7,-1) + P_SRC(6,-1) + 2) >> 2;
  if (has_tr) {
    for (int x = 8; x <= 14; x++)
      t[x] = (P_SRC(x-1,-1) + 2*P_SRC(x,-1) + P_SRC(x+1,-1) + 2) >> 2;
    t[15] = (P_SRC(14,-1) + 3*P_SRC(15,-1) + 2) >> 2;
  } else {
    for (int x = 8; x <= 15; x++)
      t[x] = P_SRC(7,-1); /* exact FFmpeg h264pred_template.c:847 */
  }
  lt = (P_SRC(-1,0) + 2*P_SRC(-1,-1) + P_SRC(0,-1) + 2) >> 2;

  switch (mode) {
    case 0:
      for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++) P_SRC(x, y) = (uint16_t)t[x];
      break;
    case 1:
      for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++) P_SRC(x, y) = (uint16_t)l[y];
      break;
    case 2: {
      int dc = 8;
      for (int i = 0; i < 8; i++) dc += l[i] + t[i];
      dc >>= 4;
      for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++) P_SRC(x, y) = (uint16_t)dc;
      break;
    }
    case 9: {
      int dc = 4;
      for (int i = 0; i < 8; i++) dc += l[i];
      dc >>= 3;
      for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++) P_SRC(x, y) = (uint16_t)dc;
      break;
    }
    case 10: {
      int dc = 4;
      for (int i = 0; i < 8; i++) dc += t[i];
      dc >>= 3;
      for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++) P_SRC(x, y) = (uint16_t)dc;
      break;
    }
    case 11:
      for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++) P_SRC(x, y) = 512;
      break;
    case 3: /* DIAG_DOWN_LEFT */
      for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++) {
          int k = x + y;
          P_SRC(x, y) = (uint16_t)((k == 14) ? ((t[14] + 3*t[15] + 2) >> 2)
                                             : ((t[k] + 2*t[k+1] + t[k+2] + 2) >> 2));
        }
      break;
    case 4: /* DIAG_DOWN_RIGHT */
      for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++) {
          if (x > y) {
            int k = x - y;
            int a = (k == 1) ? lt : t[k - 2];
            P_SRC(x, y) = (uint16_t)((a + 2*t[k - 1] + t[k] + 2) >> 2);
          } else if (x < y) {
            int k = y - x;
            int a = (k == 1) ? lt : l[k - 2];
            P_SRC(x, y) = (uint16_t)((a + 2*l[k - 1] + l[k] + 2) >> 2);
          } else {
            P_SRC(x, y) = (uint16_t)((l[0] + 2*lt + t[0] + 2) >> 2);
          }
        }
      break;
    case 5: /* VERT_RIGHT */
      for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++) {
          int zvr = 2*x - y;
          if (zvr >= 0 && (zvr & 1) == 0) {
            int k = x - (y >> 1);
            int a = (k == 0) ? lt : t[k - 1];
            P_SRC(x, y) = (uint16_t)((a + t[k] + 1) >> 1);
          } else if (zvr > 0) {
            int k = x - (y >> 1);
            int a = (k == 1) ? lt : t[k - 2];
            P_SRC(x, y) = (uint16_t)((a + 2*t[k - 1] + t[k] + 2) >> 2);
          } else if (zvr == -1) {
            P_SRC(x, y) = (uint16_t)((l[0] + 2*lt + t[0] + 2) >> 2);
          } else {
            int k = y - 2*x - 1;
            int a = (k == 1) ? lt : l[k - 2];
            P_SRC(x, y) = (uint16_t)((a + 2*l[k - 1] + l[k] + 2) >> 2);
          }
        }
      break;
    case 6: /* HOR_DOWN */
      for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++) {
          int zhd = 2*y - x;
          if (zhd >= 0 && (zhd & 1) == 0) {
            int k = y - (x >> 1);
            int a = (k == 0) ? lt : l[k - 1];
            P_SRC(x, y) = (uint16_t)((a + l[k] + 1) >> 1);
          } else if (zhd > 0) {
            int k = y - (x >> 1);
            int a = (k == 1) ? lt : l[k - 2];
            P_SRC(x, y) = (uint16_t)((a + 2*l[k - 1] + l[k] + 2) >> 2);
          } else if (zhd == -1) {
            P_SRC(x, y) = (uint16_t)((l[0] + 2*lt + t[0] + 2) >> 2);
          } else {
            int k = x - 2*y - 1;
            int a = (k == 1) ? lt : t[k - 2];
            P_SRC(x, y) = (uint16_t)((a + 2*t[k - 1] + t[k] + 2) >> 2);
          }
        }
      break;
    case 7: /* VERT_LEFT */
      for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++) {
          int k = x + (y >> 1);
          if ((y & 1) == 0)
            P_SRC(x, y) = (uint16_t)((t[k] + t[k + 1] + 1) >> 1);
          else
            P_SRC(x, y) = (uint16_t)((t[k] + 2*t[k + 1] + t[k + 2] + 2) >> 2);
        }
      break;
    case 8: /* HOR_UP */
      for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++) {
          int zhu = x + 2*y;
          if (zhu > 13)
            P_SRC(x, y) = (uint16_t)l[7];
          else if (zhu == 13)
            P_SRC(x, y) = (uint16_t)((l[6] + 3*l[7] + 2) >> 2);
          else if ((zhu & 1) == 0)
            P_SRC(x, y) = (uint16_t)((l[zhu >> 1] + l[(zhu >> 1) + 1] + 1) >> 1);
          else
            P_SRC(x, y) = (uint16_t)((l[zhu >> 1] + 2*l[(zhu >> 1) + 1] + l[(zhu >> 1) + 2] + 2) >> 2);
        }
      break;
  }
}

static void h264_pred16x16(uint16_t *src, int stride, int mode)
{
  /* Matches FFmpeg h264pred.h *_PRED8x8 numbering: 0=DC, 1=HOR, 2=VERT */
  switch (mode) {
    case 0: { /* DC_PRED8x8 */
      int dc = 16;
      for (int i = 0; i < 16; i++) dc += P_SRC(-1, i) + P_SRC(i, -1);
      dc >>= 5;
      for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++) P_SRC(x, y) = (uint16_t)dc;
      break;
    }
    case 1: /* HOR_PRED8x8 */
      for (int y = 0; y < 16; y++) {
        uint16_t v = P_SRC(-1, y);
        for (int x = 0; x < 16; x++) P_SRC(x, y) = v;
      }
      break;
    case 2: /* VERT_PRED8x8 */
      for (int y = 0; y < 16; y++)
        memcpy(&P_SRC(0, y), &P_SRC(0, -1), 16 * 2);
      break;
    case 4: { /* LEFT_DC */
      int dc = 8;
      for (int i = 0; i < 16; i++) dc += P_SRC(-1, i);
      dc >>= 4;
      for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++) P_SRC(x, y) = (uint16_t)dc;
      break;
    }
    case 5: { /* TOP_DC */
      int dc = 8;
      for (int i = 0; i < 16; i++) dc += P_SRC(i, -1);
      dc >>= 4;
      for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++) P_SRC(x, y) = (uint16_t)dc;
      break;
    }
    case 6: /* DC_128 */
      for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++) P_SRC(x, y) = 512;
      break;
    case 3: { /* PLANE */
      int H = 0, V = 0;
      for (int k = 1; k <= 8; k++) {
        H += k * (P_SRC(7 + k, -1) - P_SRC(7 - k, -1));
        V += k * (P_SRC(-1, 7 + k) - P_SRC(-1, 7 - k));
      }
      H = (5 * H + 32) >> 6;
      V = (5 * V + 32) >> 6;
      int a = 16 * (P_SRC(-1, 15) + P_SRC(15, -1) + 1) - 7 * (V + H);
      for (int y = 0; y < 16; y++) {
        int b = a;
        a += V;
        for (int x = 0; x < 16; x++) {
          P_SRC(x, y) = h264_clip10(b >> 5);
          b += H;
        }
      }
      break;
    }
  }
}

static void h264_pred8x8_chroma(uint16_t *src, int stride, int mode)
{
  switch (mode) {
    case 0: { /* DC */
      int dc0 = 0, dc1 = 0, dc2 = 0;
      for (int i = 0; i < 4; i++) {
        dc0 += P_SRC(-1, i) + P_SRC(i, -1);
        dc1 += P_SRC(4 + i, -1);
        dc2 += P_SRC(-1, 4 + i);
      }
      uint16_t d0 = (uint16_t)((dc0 + 4) >> 3);
      uint16_t d1 = (uint16_t)((dc1 + 2) >> 2);
      uint16_t d2 = (uint16_t)((dc2 + 2) >> 2);
      uint16_t d3 = (uint16_t)((dc1 + dc2 + 4) >> 3);
      for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++) {
          P_SRC(x, y) = d0;
          P_SRC(x + 4, y) = d1;
          P_SRC(x, y + 4) = d2;
          P_SRC(x + 4, y + 4) = d3;
        }
      break;
    }
    case 1: /* HOR */
      for (int y = 0; y < 8; y++) {
        uint16_t v = P_SRC(-1, y);
        for (int x = 0; x < 8; x++) P_SRC(x, y) = v;
      }
      break;
    case 2: /* VERT */
      for (int y = 0; y < 8; y++)
        memcpy(&P_SRC(0, y), &P_SRC(0, -1), 8 * 2);
      break;
    case 3: { /* PLANE */
      int H = 0, V = 0;
      for (int k = 1; k <= 4; k++) {
        H += k * (P_SRC(3 + k, -1) - P_SRC(3 - k, -1));
        V += k * (P_SRC(-1, 3 + k) - P_SRC(-1, 3 - k));
      }
      H = (17 * H + 16) >> 5;
      V = (17 * V + 16) >> 5;
      int a = 16 * (P_SRC(-1, 7) + P_SRC(7, -1) + 1) - 3 * (V + H);
      for (int y = 0; y < 8; y++) {
        int b = a;
        a += V;
        for (int x = 0; x < 8; x++) {
          P_SRC(x, y) = h264_clip10(b >> 5);
          b += H;
        }
      }
      break;
    }
    case 4: { /* LEFT_DC */
      int dc0 = 0, dc2 = 0;
      for (int i = 0; i < 4; i++) {
        dc0 += P_SRC(-1, i);
        dc2 += P_SRC(-1, 4 + i);
      }
      uint16_t d0 = (uint16_t)((dc0 + 2) >> 2);
      uint16_t d2 = (uint16_t)((dc2 + 2) >> 2);
      for (int y = 0; y < 4; y++)
        for (int x = 0; x < 8; x++) {
          P_SRC(x, y) = d0;
          P_SRC(x, y + 4) = d2;
        }
      break;
    }
    case 5: { /* TOP_DC */
      int dc0 = 0, dc1 = 0;
      for (int i = 0; i < 4; i++) {
        dc0 += P_SRC(i, -1);
        dc1 += P_SRC(4 + i, -1);
      }
      uint16_t d0 = (uint16_t)((dc0 + 2) >> 2);
      uint16_t d1 = (uint16_t)((dc1 + 2) >> 2);
      for (int y = 0; y < 8; y++)
        for (int x = 0; x < 4; x++) {
          P_SRC(x, y) = d0;
          P_SRC(x + 4, y) = d1;
        }
      break;
    }
    case 6: /* DC_128 */
      for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++) P_SRC(x, y) = 512;
      break;
    case 7: /* MAD_COW_DC_L0T */
      h264_pred8x8_chroma(src, stride, 5);
      h264_pred4x4(src, stride, 2, 0);
      break;
    case 8: /* MAD_COW_DC_0LT */
      h264_pred8x8_chroma(src, stride, 0);
      h264_pred4x4(src, stride, 10, 0);
      break;
    case 9: /* MAD_COW_DC_L00 */
      h264_pred8x8_chroma(src, stride, 4);
      h264_pred4x4(src + 4 * stride, stride, 11, 0);
      h264_pred4x4(src + 4 * stride + 4, stride, 11, 0);
      break;
    case 10: /* MAD_COW_DC_0L0 */
      h264_pred8x8_chroma(src, stride, 4);
      h264_pred4x4(src, stride, 11, 0);
      h264_pred4x4(src + 4, stride, 11, 0);
      break;
  }
}

#undef P_SRC

/* Block index -> (bx, by) in H.264 2x2 Z-order */
static inline void blk_xy4(int i, int *bx, int *by)
{
  *bx = ((i & 1) | ((i & 4) >> 1)) * 4;
  *by = (((i & 2) >> 1) | ((i & 8) >> 2)) * 4;
}

/* ---------- Core Macroblock Reconstruction (Shared SPU + Host) ---------- */

static void read_blk_coeffs(rec_reader_t *rr, h264_rec_blk_t *bh, int32_t *out_c)
{
  if (bh->flags & H264_BLK_DC_ONLY) {
    rr_read(rr, &out_c[0], 4);
  } else if (bh->flags & H264_BLK_I32) {
    rr_read(rr, out_c, (uint32_t)bh->n_elems * 4u);
  } else {
    int16_t tmp[64];
    rr_read(rr, tmp, (uint32_t)bh->n_elems * 2u);
    for (int k = 0; k < bh->n_elems; k++)
      out_c[k] = tmp[k];
  }
}

static void apply_blk_idct(uint16_t *mb_y, int sy, uint16_t *mb_cb, uint16_t *mb_cr, int sc,
                           const h264_rec_blk_t *bh, const int32_t *coeffs)
{
  int bi = bh->blk_idx;
  uint16_t *dst;
  int stride;
  if (bi < 16) {
    int bx, by;
    blk_xy4(bi, &bx, &by);
    dst = mb_y + by * sy + bx;
    stride = sy;
  } else if (bi < 20) {
    int j = bi - 16;
    dst = mb_cb + ((j >> 1) * 4) * sc + ((j & 1) * 4);
    stride = sc;
  } else {
    int j = bi - 20;
    dst = mb_cr + ((j >> 1) * 4) * sc + ((j & 1) * 4);
    stride = sc;
  }

  if (bh->flags & H264_BLK_8X8) {
    if (bh->flags & H264_BLK_DC_ONLY)
      h264_idct8_dc_add(dst, stride, coeffs[0]);
    else
      h264_idct8_add(dst, stride, coeffs);
  } else {
    if (bh->flags & H264_BLK_DC_ONLY)
      h264_idct4_dc_add(dst, stride, coeffs[0]);
    else
      h264_idct4_add(dst, stride, coeffs);
  }
}

#ifdef __SPU__

static void load_intra_borders(const h264_spu_job_t *j, int mb_x, int mb_y)
{
  const int pw = (int)j->width;
  const int cw = pw >> 1;

  if (mb_x > 0) {
    for (int y = 0; y < 16; y++) ls_y[1 + y][0] = ls_left_y[y];
    for (int y = 0; y < 8; y++) {
      ls_cb[1 + y][0] = ls_left_cb[y];
      ls_cr[1 + y][0] = ls_left_cr[y];
    }
  }
  if (mb_y > 0) {
    if (mb_y > (int)j->band_y0) {
      uint32_t need = (uint32_t)((mb_x + 2 < (int)j->mb_w) ? (mb_x + 2) : (int)j->mb_w);
      wait_row_prog(j->row_prog_ea, mb_y - 1, need, j->mb_w);
    }

    int x0 = (mb_x > 0) ? (mb_x * 16 - 1) : 0;
    int x1 = (mb_x * 16 + 32 < pw) ? (mb_x * 16 + 31) : (pw - 1);
    int byte_x0 = x0 * 2, byte_x1 = (x1 + 1) * 2;
    int al_x0 = byte_x0 & ~15;
    uint64_t ea_y = j->data_ea[0] + (int64_t)(mb_y * 16 - 1) * j->linesize[0] + (uint32_t)al_x0;
    uint8_t *raw = spu_dma_get_unaligned((uint8_t *)ls_top_scr, ea_y,
                                         (uint32_t)(byte_x1 - al_x0), TAG_TOP);
    const uint16_t *sp = (const uint16_t *)(const void *)(raw + (byte_x0 - al_x0));
    int dst_off = (mb_x > 0) ? 0 : 1;
    int cnt = x1 - x0 + 1;
    memcpy(&ls_y[0][dst_off], sp, (size_t)cnt * 2u);

    int cx0 = (mb_x > 0) ? (mb_x * 8 - 1) : 0;
    int cx1 = (mb_x * 8 + 8 < cw) ? (mb_x * 8 + 7) : (cw - 1);
    int cbx0 = cx0 * 2, cbx1 = (cx1 + 1) * 2;
    int cal0 = cbx0 & ~15;
    int cdst = (mb_x > 0) ? 0 : 1;
    int ccnt = cx1 - cx0 + 1;

    uint64_t ea_cb = j->data_ea[1] + (int64_t)(mb_y * 8 - 1) * j->linesize[1] + (uint32_t)cal0;
    raw = spu_dma_get_unaligned((uint8_t *)ls_top_scr, ea_cb, (uint32_t)(cbx1 - cal0), TAG_TOP);
    memcpy(&ls_cb[0][cdst], raw + (cbx0 - cal0), (size_t)ccnt * 2u);

    uint64_t ea_cr = j->data_ea[2] + (int64_t)(mb_y * 8 - 1) * j->linesize[2] + (uint32_t)cal0;
    raw = spu_dma_get_unaligned((uint8_t *)ls_top_scr, ea_cr, (uint32_t)(cbx1 - cal0), TAG_TOP);
    memcpy(&ls_cr[0][cdst], raw + (cbx0 - cal0), (size_t)ccnt * 2u);
  }
}

void h264_spu_recon_rows(const h264_spu_job_t *j)
{
  const int mb_w = (int)j->mb_w;
  const int mb_h = (int)j->mb_h;
  const int pw   = (int)j->width;
  const int ph   = (int)j->height;
  const int cw   = pw >> 1;
  const int ch   = ph >> 1;

  const int band_y1 = j->row_end ? (int)j->row_end : mb_h;
  spu_dma_get_sync(&ls_hdr, j->hdr_ea, sizeof(ls_hdr), TAG_TOP);
  uint32_t rt_sz = ((uint32_t)mb_h * sizeof(h264_spu_row_entry_t) + 15u) & ~15u;
  spu_dma_get_sync(ls_row_tab, j->row_tab_ea, rt_sz, TAG_TOP);

  for (int mb_y = (int)j->row_start; mb_y < band_y1; mb_y += (int)j->row_step) {
    rec_reader_t rr;
    rr_init(&rr, j->rec_ea + ls_row_tab[mb_y].off, ls_row_tab[mb_y].bytes);

    int out_buf = 0;
    int batch_x0 = 0;
    int batch_n = 0;
    int put_inflight[2] = { 0, 0 };

    for (int mb_x = 0; mb_x < mb_w; mb_x++) {
      h264_rec_mb_t mh;
      rr_read(&rr, &mh, sizeof(mh));

      uint16_t *mb_y_dst  = &ls_y[1][1];
      uint16_t *mb_cb_dst = &ls_cb[1][1];
      uint16_t *mb_cr_dst = &ls_cr[1][1];

      if (mh.mb_type == H264_MB_INTRA_PCM) {
        for (int r = 0; r < 16; r++) rr_read(&rr, mb_y_dst + r * H264_LS_STRIDE_Y, 16 * 2);
        for (int r = 0; r < 8; r++)  rr_read(&rr, mb_cb_dst + r * H264_LS_STRIDE_C, 8 * 2);
        for (int r = 0; r < 8; r++)  rr_read(&rr, mb_cr_dst + r * H264_LS_STRIDE_C, 8 * 2);
      } else if (mh.mb_type == H264_MB_INTER) {
        for (int p = 0; p < mh.n_parts; p++) {
          h264_rec_part_t pt;
          rr_read(&rr, &pt, sizeof(pt));

          int x0 = pt.x0, y0 = pt.y0, w = pt.w, h = pt.h;
          int cx0 = x0 >> 1, cy0 = y0 >> 1, cw_p = w >> 1, ch_p = h >> 1;
          int has_l0 = (pt.flags & H264_PART_L0) != 0;
          int has_l1 = (pt.flags & H264_PART_L1) != 0;
          int wt     = (pt.flags & H264_PART_WEIGHTED) != 0;

          uint16_t *dy  = mb_y_dst  + y0 * H264_LS_STRIDE_Y + x0;
          uint16_t *dcb = mb_cb_dst + cy0 * H264_LS_STRIDE_C + cx0;
          uint16_t *dcr = mb_cr_dst + cy0 * H264_LS_STRIDE_C + cx0;

          if (has_l0) {
            int mx = mb_x * 64 + x0 * 4 + pt.mv0x;
            int my = mb_y * 64 + y0 * 4 + pt.mv0y;
            int fmx = mx >> 2, fmy = my >> 2;
            int smx = mx & 3, smy = my & 3;
            int pad_r = smx ? 3 : 0, pad_b = smy ? 3 : 0;
            int pad_l = smx ? 2 : 0, pad_t = smy ? 2 : 0;
            fetch_patch_u16(&ls_ref_y[0][0], H264_REF_Y_STRIDE,
                            ls_hdr.ref_ea[0][pt.ref0][0], ls_hdr.ref_ls[0],
                            pw, ph, fmx - pad_l, fmy - pad_t, w + pad_l + pad_r, h + pad_t + pad_b);
            mc_luma_qpel(dy, H264_LS_STRIDE_Y, &ls_ref_y[pad_t][pad_l], H264_REF_Y_STRIDE,
                         &ls_hv_tmp[0][0], w, h, smx, smy);

            int cmx = mx >> 3, cmy = my >> 3;
            int cfx = mx & 7, cfy = my & 7;
            fetch_patch_u16(&ls_ref_c[0][0][0], H264_REF_C_STRIDE,
                            ls_hdr.ref_ea[0][pt.ref0][1], ls_hdr.ref_ls[1],
                            cw, ch, cmx, cmy, cw_p + (cfx ? 1 : 0), ch_p + (cfy ? 1 : 0));
            mc_chroma_epel(dcb, H264_LS_STRIDE_C, &ls_ref_c[0][0][0], H264_REF_C_STRIDE,
                           cw_p, ch_p, cfx, cfy);
            fetch_patch_u16(&ls_ref_c[1][0][0], H264_REF_C_STRIDE,
                            ls_hdr.ref_ea[0][pt.ref0][2], ls_hdr.ref_ls[1],
                            cw, ch, cmx, cmy, cw_p + (cfx ? 1 : 0), ch_p + (cfy ? 1 : 0));
            mc_chroma_epel(dcr, H264_LS_STRIDE_C, &ls_ref_c[1][0][0], H264_REF_C_STRIDE,
                           cw_p, ch_p, cfx, cfy);
          }

          if (has_l1) {
            uint16_t *ty  = has_l0 ? &ls_tmp_y[0][0]  : dy;
            uint16_t *tcb = has_l0 ? &ls_tmp_cb[0][0] : dcb;
            uint16_t *tcr = has_l0 ? &ls_tmp_cr[0][0] : dcr;
            int tys  = has_l0 ? 16 : H264_LS_STRIDE_Y;
            int tcs  = has_l0 ? 8  : H264_LS_STRIDE_C;

            int mx = mb_x * 64 + x0 * 4 + pt.mv1x;
            int my = mb_y * 64 + y0 * 4 + pt.mv1y;
            int fmx = mx >> 2, fmy = my >> 2;
            int smx = mx & 3, smy = my & 3;
            int pad_r = smx ? 3 : 0, pad_b = smy ? 3 : 0;
            int pad_l = smx ? 2 : 0, pad_t = smy ? 2 : 0;
            fetch_patch_u16(&ls_ref_y[0][0], H264_REF_Y_STRIDE,
                            ls_hdr.ref_ea[1][pt.ref1][0], ls_hdr.ref_ls[0],
                            pw, ph, fmx - pad_l, fmy - pad_t, w + pad_l + pad_r, h + pad_t + pad_b);
            mc_luma_qpel(ty, tys, &ls_ref_y[pad_t][pad_l], H264_REF_Y_STRIDE,
                         &ls_hv_tmp[0][0], w, h, smx, smy);

            int cmx = mx >> 3, cmy = my >> 3;
            int cfx = mx & 7, cfy = my & 7;
            fetch_patch_u16(&ls_ref_c[0][0][0], H264_REF_C_STRIDE,
                            ls_hdr.ref_ea[1][pt.ref1][1], ls_hdr.ref_ls[1],
                            cw, ch, cmx, cmy, cw_p + (cfx ? 1 : 0), ch_p + (cfy ? 1 : 0));
            mc_chroma_epel(tcb, tcs, &ls_ref_c[0][0][0], H264_REF_C_STRIDE,
                           cw_p, ch_p, cfx, cfy);
            fetch_patch_u16(&ls_ref_c[1][0][0], H264_REF_C_STRIDE,
                            ls_hdr.ref_ea[1][pt.ref1][2], ls_hdr.ref_ls[1],
                            cw, ch, cmx, cmy, cw_p + (cfx ? 1 : 0), ch_p + (cfy ? 1 : 0));
            mc_chroma_epel(tcr, tcs, &ls_ref_c[1][0][0], H264_REF_C_STRIDE,
                           cw_p, ch_p, cfx, cfy);

            if (has_l0) {
              if (wt && ls_hdr.use_weight == 2) {
                int w0 = ls_hdr.implicit_weight[pt.ref0][pt.ref1];
                int w1 = 64 - w0;
                apply_biweight(dy,  H264_LS_STRIDE_Y, ty,  tys, w,    h,    5, w0, w1, 0);
                apply_biweight(dcb, H264_LS_STRIDE_C, tcb, tcs, cw_p, ch_p, 5, w0, w1, 0);
                apply_biweight(dcr, H264_LS_STRIDE_C, tcr, tcs, cw_p, ch_p, 5, w0, w1, 0);
              } else if (wt && ls_hdr.use_weight == 1) {
                apply_biweight(dy, H264_LS_STRIDE_Y, ty, tys, w, h,
                               ls_hdr.luma_log2_denom,
                               ls_hdr.luma_weight[0][pt.ref0][0],
                               ls_hdr.luma_weight[1][pt.ref1][0],
                               ls_hdr.luma_weight[0][pt.ref0][1] + ls_hdr.luma_weight[1][pt.ref1][1]);
                apply_biweight(dcb, H264_LS_STRIDE_C, tcb, tcs, cw_p, ch_p,
                               ls_hdr.chroma_log2_denom,
                               ls_hdr.chroma_weight[0][pt.ref0][0][0],
                               ls_hdr.chroma_weight[1][pt.ref1][0][0],
                               ls_hdr.chroma_weight[0][pt.ref0][0][1] + ls_hdr.chroma_weight[1][pt.ref1][0][1]);
                apply_biweight(dcr, H264_LS_STRIDE_C, tcr, tcs, cw_p, ch_p,
                               ls_hdr.chroma_log2_denom,
                               ls_hdr.chroma_weight[0][pt.ref0][1][0],
                               ls_hdr.chroma_weight[1][pt.ref1][1][0],
                               ls_hdr.chroma_weight[0][pt.ref0][1][1] + ls_hdr.chroma_weight[1][pt.ref1][1][1]);
              } else {
                l2_avg_u16(dy,  H264_LS_STRIDE_Y, dy,  H264_LS_STRIDE_Y, ty,  tys, w,    h);
                l2_avg_u16(dcb, H264_LS_STRIDE_C, dcb, H264_LS_STRIDE_C, tcb, tcs, cw_p, ch_p);
                l2_avg_u16(dcr, H264_LS_STRIDE_C, dcr, H264_LS_STRIDE_C, tcr, tcs, cw_p, ch_p);
              }
            }
          }

          if (wt && (has_l0 ^ has_l1) && ls_hdr.use_weight == 1) {
            int l = has_l1 ? 1 : 0;
            int r = has_l1 ? pt.ref1 : pt.ref0;
            apply_weight1(dy, H264_LS_STRIDE_Y, w, h,
                          ls_hdr.luma_log2_denom,
                          ls_hdr.luma_weight[l][r][0],
                          ls_hdr.luma_weight[l][r][1]);
            if (ls_hdr.use_weight_chroma) {
              apply_weight1(dcb, H264_LS_STRIDE_C, cw_p, ch_p,
                            ls_hdr.chroma_log2_denom,
                            ls_hdr.chroma_weight[l][r][0][0],
                            ls_hdr.chroma_weight[l][r][0][1]);
              apply_weight1(dcr, H264_LS_STRIDE_C, cw_p, ch_p,
                            ls_hdr.chroma_log2_denom,
                            ls_hdr.chroma_weight[l][r][1][0],
                            ls_hdr.chroma_weight[l][r][1][1]);
            }
          }
        }

        if (mh.has_residual) {
          uint32_t mask = 0;
          rr_read(&rr, &mask, 4);
          for (int b = 0; b < 24; b++) {
            if (!(mask & (1u << b)))
              continue;
            h264_rec_blk_t bh;
            rr_read(&rr, &bh, sizeof(bh));
            read_blk_coeffs(&rr, &bh, ls_coeff_buf);
            apply_blk_idct(mb_y_dst, H264_LS_STRIDE_Y, mb_cb_dst, mb_cr_dst, H264_LS_STRIDE_C,
                           &bh, ls_coeff_buf);
          }
        }
      } else {
        /* INTRA MB: load unfiltered top/left borders first (synchronizing row_prog if mb_y > 0) */
        load_intra_borders(j, mb_x, mb_y);

        h264_rec_intra_t ir;
        rr_read(&rr, &ir, sizeof(ir));

        uint32_t mask = 0;
        if (mh.has_residual)
          rr_read(&rr, &mask, 4);

        /* Chroma intra prediction */
        h264_pred8x8_chroma(mb_cb_dst, H264_LS_STRIDE_C, ir.chroma_mode);
        h264_pred8x8_chroma(mb_cr_dst, H264_LS_STRIDE_C, ir.chroma_mode);

        if (mh.mb_type == H264_MB_INTRA_4x4) {
          for (int i = 0; i < 16; i++) {
            int bx, by;
            blk_xy4(i, &bx, &by);
            h264_pred4x4(mb_y_dst + by * H264_LS_STRIDE_Y + bx, H264_LS_STRIDE_Y,
                         ir.modes[i], (ir.tr_avail << i) & 0x8000);
            if (mask & (1u << i)) {
              h264_rec_blk_t bh;
              rr_read(&rr, &bh, sizeof(bh));
              read_blk_coeffs(&rr, &bh, ls_coeff_buf);
              apply_blk_idct(mb_y_dst, H264_LS_STRIDE_Y, mb_cb_dst, mb_cr_dst, H264_LS_STRIDE_C,
                             &bh, ls_coeff_buf);
            }
          }
        } else if (mh.mb_type == H264_MB_INTRA_8x8) {
          for (int i = 0; i < 16; i += 4) {
            int bx, by;
            blk_xy4(i, &bx, &by);
            h264_pred8x8l(mb_y_dst + by * H264_LS_STRIDE_Y + bx, H264_LS_STRIDE_Y,
                          ir.modes[i >> 2],
                          (ir.tl_avail << i) & 0x8000,
                          (ir.tr_avail << i) & 0x4000);
            if (mask & (1u << i)) {
              h264_rec_blk_t bh;
              rr_read(&rr, &bh, sizeof(bh));
              read_blk_coeffs(&rr, &bh, ls_coeff_buf);
              apply_blk_idct(mb_y_dst, H264_LS_STRIDE_Y, mb_cb_dst, mb_cr_dst, H264_LS_STRIDE_C,
                             &bh, ls_coeff_buf);
            }
          }
        } else { /* INTRA_16x16 */
          h264_pred16x16(mb_y_dst, H264_LS_STRIDE_Y, ir.modes[0]);
          for (int i = 0; i < 16; i++) {
            if (mask & (1u << i)) {
              h264_rec_blk_t bh;
              rr_read(&rr, &bh, sizeof(bh));
              read_blk_coeffs(&rr, &bh, ls_coeff_buf);
              apply_blk_idct(mb_y_dst, H264_LS_STRIDE_Y, mb_cb_dst, mb_cr_dst, H264_LS_STRIDE_C,
                             &bh, ls_coeff_buf);
            }
          }
        }

        /* Chroma residuals */
        for (int b = 16; b < 24; b++) {
          if (mask & (1u << b)) {
            h264_rec_blk_t bh;
            rr_read(&rr, &bh, sizeof(bh));
            read_blk_coeffs(&rr, &bh, ls_coeff_buf);
            apply_blk_idct(mb_y_dst, H264_LS_STRIDE_Y, mb_cb_dst, mb_cr_dst, H264_LS_STRIDE_C,
                           &bh, ls_coeff_buf);
          }
        }
      }

      /* Save right edge for next MB's intra prediction */
      for (int r = 0; r < 16; r++) ls_left_y[r] = mb_y_dst[r * H264_LS_STRIDE_Y + 15];
      for (int r = 0; r < 8; r++) {
        ls_left_cb[r] = mb_cb_dst[r * H264_LS_STRIDE_C + 7];
        ls_left_cr[r] = mb_cr_dst[r * H264_LS_STRIDE_C + 7];
      }

      /* Copy MB into outbound batch slot */
      for (int r = 0; r < 16; r++)
        memcpy(ls_out[out_buf][batch_n].y[r], mb_y_dst + r * H264_LS_STRIDE_Y, 16 * 2);
      for (int r = 0; r < 8; r++) {
        memcpy(ls_out[out_buf][batch_n].cb[r], mb_cb_dst + r * H264_LS_STRIDE_C, 8 * 2);
        memcpy(ls_out[out_buf][batch_n].cr[r], mb_cr_dst + r * H264_LS_STRIDE_C, 8 * 2);
      }
      batch_n++;

      if (batch_n == H264_OUT_BATCH || mb_x == mb_w - 1) {
        flush_out_batch(j, mb_y, batch_x0, batch_n, out_buf, &put_inflight[out_buf]);
        out_buf ^= 1;
        batch_x0 = mb_x + 1;
        batch_n = 0;
      }
    }

    if (put_inflight[0]) spu_dma_wait(TAG_PUT0);
    if (put_inflight[1]) spu_dma_wait(TAG_PUT1);
    rr_finish(&rr);
  }

  (void)ls_idct_tmp;
}

#else /* Portable Host Reference Entry Point (used for bit-exact verification) */

static void host_fetch_patch_u16(uint16_t *dst, int dst_s, const uint16_t *plane, int plane_s,
                                 int pw, int ph, int rx0, int ry0, int rw, int rh)
{
  for (int y = 0; y < rh; y++) {
    int cy = h264_clamp(ry0 + y, 0, ph - 1);
    for (int x = 0; x < rw; x++) {
      int cx = h264_clamp(rx0 + x, 0, pw - 1);
      dst[y * dst_s + x] = plane[cy * plane_s + cx];
    }
  }
}

void h264_host_recon_frame(uint16_t *cur_y, uint16_t *cur_cb, uint16_t *cur_cr,
                           int ls_y_px, int ls_c_px, int pw, int ph, int mb_w, int mb_h,
                           const h264_spu_recon_hdr_t *hdr,
                           const uint16_t *const ref_y[2][H264_SPU_MAX_REFS],
                           const uint16_t *const ref_cb[2][H264_SPU_MAX_REFS],
                           const uint16_t *const ref_cr[2][H264_SPU_MAX_REFS],
                           const h264_spu_row_entry_t *row_tab,
                           const uint8_t *rec_buf)
{
  int cw = pw >> 1, ch = ph >> 1;
  uint16_t ly[17][H264_LS_STRIDE_Y];
  uint16_t lcb[9][H264_LS_STRIDE_C];
  uint16_t lcr[9][H264_LS_STRIDE_C];
  uint16_t ry[22][H264_REF_Y_STRIDE];
  uint16_t rc[2][10][H264_REF_C_STRIDE];
  uint16_t ty[16][16], tcb[8][8], tcr[8][8];
  int16_t  hv_tmp[21][16];
  int32_t  coeff[64];

  for (int mb_y = 0; mb_y < mb_h; mb_y++) {
    rec_reader_t rr = { rec_buf + row_tab[mb_y].off, 0, row_tab[mb_y].bytes };
    for (int mb_x = 0; mb_x < mb_w; mb_x++) {
      h264_rec_mb_t mh;
      rr_read(&rr, &mh, sizeof(mh));

      uint16_t *mb_y_dst  = &ly[1][1];
      uint16_t *mb_cb_dst = &lcb[1][1];
      uint16_t *mb_cr_dst = &lcr[1][1];

      if (mh.mb_type == H264_MB_INTRA_PCM) {
        for (int r = 0; r < 16; r++) rr_read(&rr, mb_y_dst + r * H264_LS_STRIDE_Y, 32);
        for (int r = 0; r < 8; r++)  rr_read(&rr, mb_cb_dst + r * H264_LS_STRIDE_C, 16);
        for (int r = 0; r < 8; r++)  rr_read(&rr, mb_cr_dst + r * H264_LS_STRIDE_C, 16);
      } else if (mh.mb_type == H264_MB_INTER) {
        for (int p = 0; p < mh.n_parts; p++) {
          h264_rec_part_t pt;
          rr_read(&rr, &pt, sizeof(pt));
          int x0 = pt.x0, y0 = pt.y0, w = pt.w, h = pt.h;
          int cx0 = x0 >> 1, cy0 = y0 >> 1, cw_p = w >> 1, ch_p = h >> 1;
          int has_l0 = (pt.flags & H264_PART_L0) != 0;
          int has_l1 = (pt.flags & H264_PART_L1) != 0;
          int wt     = (pt.flags & H264_PART_WEIGHTED) != 0;
          uint16_t *dy  = mb_y_dst  + y0 * H264_LS_STRIDE_Y + x0;
          uint16_t *dcb = mb_cb_dst + cy0 * H264_LS_STRIDE_C + cx0;
          uint16_t *dcr = mb_cr_dst + cy0 * H264_LS_STRIDE_C + cx0;

          if (has_l0) {
            int mx = mb_x * 64 + x0 * 4 + pt.mv0x, my = mb_y * 64 + y0 * 4 + pt.mv0y;
            int fmx = mx >> 2, fmy = my >> 2, smx = mx & 3, smy = my & 3;
            int pr = smx ? 3 : 0, pb = smy ? 3 : 0, pl = smx ? 2 : 0, pt_m = smy ? 2 : 0;
            host_fetch_patch_u16(&ry[0][0], H264_REF_Y_STRIDE, ref_y[0][pt.ref0], ls_y_px,
                                 pw, ph, fmx - pl, fmy - pt_m, w + pl + pr, h + pt_m + pb);
            mc_luma_qpel(dy, H264_LS_STRIDE_Y, &ry[pt_m][pl], H264_REF_Y_STRIDE, &hv_tmp[0][0], w, h, smx, smy);
            int cmx = mx >> 3, cmy = my >> 3, cfx = mx & 7, cfy = my & 7;
            host_fetch_patch_u16(&rc[0][0][0], H264_REF_C_STRIDE, ref_cb[0][pt.ref0], ls_c_px,
                                 cw, ch, cmx, cmy, cw_p + (cfx ? 1 : 0), ch_p + (cfy ? 1 : 0));
            mc_chroma_epel(dcb, H264_LS_STRIDE_C, &rc[0][0][0], H264_REF_C_STRIDE, cw_p, ch_p, cfx, cfy);
            host_fetch_patch_u16(&rc[1][0][0], H264_REF_C_STRIDE, ref_cr[0][pt.ref0], ls_c_px,
                                 cw, ch, cmx, cmy, cw_p + (cfx ? 1 : 0), ch_p + (cfy ? 1 : 0));
            mc_chroma_epel(dcr, H264_LS_STRIDE_C, &rc[1][0][0], H264_REF_C_STRIDE, cw_p, ch_p, cfx, cfy);
          }
          if (has_l1) {
            uint16_t *py  = has_l0 ? &ty[0][0]  : dy;
            uint16_t *pcb = has_l0 ? &tcb[0][0] : dcb;
            uint16_t *pcr = has_l0 ? &tcr[0][0] : dcr;
            int pys = has_l0 ? 16 : H264_LS_STRIDE_Y;
            int pcs = has_l0 ? 8  : H264_LS_STRIDE_C;
            int mx = mb_x * 64 + x0 * 4 + pt.mv1x, my = mb_y * 64 + y0 * 4 + pt.mv1y;
            int fmx = mx >> 2, fmy = my >> 2, smx = mx & 3, smy = my & 3;
            int pr = smx ? 3 : 0, pb = smy ? 3 : 0, pl = smx ? 2 : 0, pt_m = smy ? 2 : 0;
            host_fetch_patch_u16(&ry[0][0], H264_REF_Y_STRIDE, ref_y[1][pt.ref1], ls_y_px,
                                 pw, ph, fmx - pl, fmy - pt_m, w + pl + pr, h + pt_m + pb);
            mc_luma_qpel(py, pys, &ry[pt_m][pl], H264_REF_Y_STRIDE, &hv_tmp[0][0], w, h, smx, smy);
            int cmx = mx >> 3, cmy = my >> 3, cfx = mx & 7, cfy = my & 7;
            host_fetch_patch_u16(&rc[0][0][0], H264_REF_C_STRIDE, ref_cb[1][pt.ref1], ls_c_px,
                                 cw, ch, cmx, cmy, cw_p + (cfx ? 1 : 0), ch_p + (cfy ? 1 : 0));
            mc_chroma_epel(pcb, pcs, &rc[0][0][0], H264_REF_C_STRIDE, cw_p, ch_p, cfx, cfy);
            host_fetch_patch_u16(&rc[1][0][0], H264_REF_C_STRIDE, ref_cr[1][pt.ref1], ls_c_px,
                                 cw, ch, cmx, cmy, cw_p + (cfx ? 1 : 0), ch_p + (cfy ? 1 : 0));
            mc_chroma_epel(pcr, pcs, &rc[1][0][0], H264_REF_C_STRIDE, cw_p, ch_p, cfx, cfy);
            if (has_l0) {
              if (wt && hdr->use_weight == 2) {
                int w0 = hdr->implicit_weight[pt.ref0][pt.ref1], w1 = 64 - w0;
                apply_biweight(dy, H264_LS_STRIDE_Y, py, pys, w, h, 5, w0, w1, 0);
                apply_biweight(dcb, H264_LS_STRIDE_C, pcb, pcs, cw_p, ch_p, 5, w0, w1, 0);
                apply_biweight(dcr, H264_LS_STRIDE_C, pcr, pcs, cw_p, ch_p, 5, w0, w1, 0);
              } else if (wt && hdr->use_weight == 1) {
                apply_biweight(dy, H264_LS_STRIDE_Y, py, pys, w, h, hdr->luma_log2_denom,
                               hdr->luma_weight[0][pt.ref0][0], hdr->luma_weight[1][pt.ref1][0],
                               hdr->luma_weight[0][pt.ref0][1] + hdr->luma_weight[1][pt.ref1][1]);
                apply_biweight(dcb, H264_LS_STRIDE_C, pcb, pcs, cw_p, ch_p, hdr->chroma_log2_denom,
                               hdr->chroma_weight[0][pt.ref0][0][0], hdr->chroma_weight[1][pt.ref1][0][0],
                               hdr->chroma_weight[0][pt.ref0][0][1] + hdr->chroma_weight[1][pt.ref1][0][1]);
                apply_biweight(dcr, H264_LS_STRIDE_C, pcr, pcs, cw_p, ch_p, hdr->chroma_log2_denom,
                               hdr->chroma_weight[0][pt.ref0][1][0], hdr->chroma_weight[1][pt.ref1][1][0],
                               hdr->chroma_weight[0][pt.ref0][1][1] + hdr->chroma_weight[1][pt.ref1][1][1]);
              } else {
                l2_avg_u16(dy, H264_LS_STRIDE_Y, dy, H264_LS_STRIDE_Y, py, pys, w, h);
                l2_avg_u16(dcb, H264_LS_STRIDE_C, dcb, H264_LS_STRIDE_C, pcb, pcs, cw_p, ch_p);
                l2_avg_u16(dcr, H264_LS_STRIDE_C, dcr, H264_LS_STRIDE_C, pcr, pcs, cw_p, ch_p);
              }
            }
          }
          if (wt && (has_l0 ^ has_l1) && hdr->use_weight == 1) {
            int l = has_l1 ? 1 : 0, r = has_l1 ? pt.ref1 : pt.ref0;
            apply_weight1(dy, H264_LS_STRIDE_Y, w, h, hdr->luma_log2_denom,
                          hdr->luma_weight[l][r][0], hdr->luma_weight[l][r][1]);
            if (hdr->use_weight_chroma) {
              apply_weight1(dcb, H264_LS_STRIDE_C, cw_p, ch_p, hdr->chroma_log2_denom,
                            hdr->chroma_weight[l][r][0][0], hdr->chroma_weight[l][r][0][1]);
              apply_weight1(dcr, H264_LS_STRIDE_C, cw_p, ch_p, hdr->chroma_log2_denom,
                            hdr->chroma_weight[l][r][1][0], hdr->chroma_weight[l][r][1][1]);
            }
          }
        }
        if (mh.has_residual) {
          uint32_t mask = 0;
          rr_read(&rr, &mask, 4);
          for (int b = 0; b < 24; b++) {
            if (!(mask & (1u << b))) continue;
            h264_rec_blk_t bh;
            rr_read(&rr, &bh, sizeof(bh));
            read_blk_coeffs(&rr, &bh, coeff);
            apply_blk_idct(mb_y_dst, H264_LS_STRIDE_Y, mb_cb_dst, mb_cr_dst, H264_LS_STRIDE_C, &bh, coeff);
          }
        }
      } else {
        if (mb_x > 0) {
          for (int y = 0; y < 16; y++) ly[1 + y][0] = cur_y[(mb_y * 16 + y) * ls_y_px + mb_x * 16 - 1];
          for (int y = 0; y < 8; y++) {
            lcb[1 + y][0] = cur_cb[(mb_y * 8 + y) * ls_c_px + mb_x * 8 - 1];
            lcr[1 + y][0] = cur_cr[(mb_y * 8 + y) * ls_c_px + mb_x * 8 - 1];
          }
        }
        if (mb_y > 0) {
          int x0 = (mb_x > 0) ? (mb_x * 16 - 1) : 0;
          int x1 = (mb_x * 16 + 32 < pw) ? (mb_x * 16 + 31) : (pw - 1);
          memcpy(&ly[0][mb_x > 0 ? 0 : 1], &cur_y[(mb_y * 16 - 1) * ls_y_px + x0], (size_t)(x1 - x0 + 1) * 2);
          int cx0 = (mb_x > 0) ? (mb_x * 8 - 1) : 0;
          int cx1 = (mb_x * 8 + 8 < cw) ? (mb_x * 8 + 7) : (cw - 1);
          memcpy(&lcb[0][mb_x > 0 ? 0 : 1], &cur_cb[(mb_y * 8 - 1) * ls_c_px + cx0], (size_t)(cx1 - cx0 + 1) * 2);
          memcpy(&lcr[0][mb_x > 0 ? 0 : 1], &cur_cr[(mb_y * 8 - 1) * ls_c_px + cx0], (size_t)(cx1 - cx0 + 1) * 2);
        }
        h264_rec_intra_t ir;
        rr_read(&rr, &ir, sizeof(ir));
        uint32_t mask = 0;
        if (mh.has_residual) rr_read(&rr, &mask, 4);
        h264_pred8x8_chroma(mb_cb_dst, H264_LS_STRIDE_C, ir.chroma_mode);
        h264_pred8x8_chroma(mb_cr_dst, H264_LS_STRIDE_C, ir.chroma_mode);
        if (mh.mb_type == H264_MB_INTRA_4x4) {
          for (int i = 0; i < 16; i++) {
            int bx, by;
            blk_xy4(i, &bx, &by);
            h264_pred4x4(mb_y_dst + by * H264_LS_STRIDE_Y + bx, H264_LS_STRIDE_Y,
                         ir.modes[i], (ir.tr_avail << i) & 0x8000);
            if (mask & (1u << i)) {
              h264_rec_blk_t bh;
              rr_read(&rr, &bh, sizeof(bh));
              read_blk_coeffs(&rr, &bh, coeff);
              apply_blk_idct(mb_y_dst, H264_LS_STRIDE_Y, mb_cb_dst, mb_cr_dst, H264_LS_STRIDE_C, &bh, coeff);
            }
          }
        } else if (mh.mb_type == H264_MB_INTRA_8x8) {
          for (int i = 0; i < 16; i += 4) {
            int bx, by;
            blk_xy4(i, &bx, &by);
            h264_pred8x8l(mb_y_dst + by * H264_LS_STRIDE_Y + bx, H264_LS_STRIDE_Y,
                          ir.modes[i >> 2], (ir.tl_avail << i) & 0x8000, (ir.tr_avail << i) & 0x4000);
            if (mask & (1u << i)) {
              h264_rec_blk_t bh;
              rr_read(&rr, &bh, sizeof(bh));
              read_blk_coeffs(&rr, &bh, coeff);
              apply_blk_idct(mb_y_dst, H264_LS_STRIDE_Y, mb_cb_dst, mb_cr_dst, H264_LS_STRIDE_C, &bh, coeff);
            }
          }
        } else {
          h264_pred16x16(mb_y_dst, H264_LS_STRIDE_Y, ir.modes[0]);
          for (int i = 0; i < 16; i++) {
            if (mask & (1u << i)) {
              h264_rec_blk_t bh;
              rr_read(&rr, &bh, sizeof(bh));
              read_blk_coeffs(&rr, &bh, coeff);
              apply_blk_idct(mb_y_dst, H264_LS_STRIDE_Y, mb_cb_dst, mb_cr_dst, H264_LS_STRIDE_C, &bh, coeff);
            }
          }
        }
        for (int b = 16; b < 24; b++) {
          if (mask & (1u << b)) {
            h264_rec_blk_t bh;
            rr_read(&rr, &bh, sizeof(bh));
            read_blk_coeffs(&rr, &bh, coeff);
            apply_blk_idct(mb_y_dst, H264_LS_STRIDE_Y, mb_cb_dst, mb_cr_dst, H264_LS_STRIDE_C, &bh, coeff);
          }
        }
      }

      for (int r = 0; r < 16; r++)
        memcpy(&cur_y[(mb_y * 16 + r) * ls_y_px + mb_x * 16], mb_y_dst + r * H264_LS_STRIDE_Y, 32);
      for (int r = 0; r < 8; r++) {
        memcpy(&cur_cb[(mb_y * 8 + r) * ls_c_px + mb_x * 8], mb_cb_dst + r * H264_LS_STRIDE_C, 16);
        memcpy(&cur_cr[(mb_y * 8 + r) * ls_c_px + mb_x * 8], mb_cr_dst + r * H264_LS_STRIDE_C, 16);
      }
    }
  }
}

#endif /* __SPU__ */
