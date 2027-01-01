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

#define H264_LS_STRIDE_Y  48   /* uint16_t (96B, 16B aligned): [7]=left, [8..23]=MB, [24..39]=top-right */
#define H264_LS_STRIDE_C  24   /* uint16_t (48B, 16B aligned): [7]=left, [8..15]=MB */
#define H264_LS_ORIG_X    8    /* MB pixel x=0 starts at column 8 (16-byte aligned!) */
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

static uint16_t ls_y[17][H264_LS_STRIDE_Y] __attribute__((aligned(128)));
static uint16_t ls_cb[9][H264_LS_STRIDE_C] __attribute__((aligned(128)));
static uint16_t ls_cr[9][H264_LS_STRIDE_C] __attribute__((aligned(128)));

static uint16_t ls_tmp_y[16][16] __attribute__((aligned(16)));
static uint16_t ls_tmp_cb[8][8]  __attribute__((aligned(16)));
static uint16_t ls_tmp_cr[8][8]  __attribute__((aligned(16)));

/* Extra +1 row guarantees unaligned vec_ushort8 loads never touch outside buffer */
static uint16_t ls_ref_y[2][23][H264_REF_Y_STRIDE] __attribute__((aligned(16)));
static uint16_t ls_ref_c[2][2][11][H264_REF_C_STRIDE] __attribute__((aligned(16)));
static uint16_t ls_ref_dma_y[2][23][H264_REF_Y_STRIDE] __attribute__((aligned(16)));
static uint16_t ls_ref_dma_c[2][2][11][H264_REF_C_STRIDE] __attribute__((aligned(16)));
static mfc_list_element_t ls_get_lst_y[2][24] __attribute__((aligned(16)));
static mfc_list_element_t ls_get_lst_c[2][2][12] __attribute__((aligned(16)));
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
static uint16_t ls_top_scr[3][64] __attribute__((aligned(16)));

static int16_t  ls_hv_tmp[21][16] __attribute__((aligned(16)));
static int32_t  ls_coeff_buf[64] __attribute__((aligned(16)));

/* ---------- SPU DMA Helpers ---------- */

#define TAG_REC0    1
#define TAG_REC1    2
#define TAG_REF_Y0  3
#define TAG_PUT0    4
#define TAG_PUT1    5
#define TAG_TOP     6
#define TAG_PROG    7
#define TAG_REF_C0  8
#define TAG_REF_Y1  9
#define TAG_REF_C1  10

typedef struct ref_patch {
  const uint16_t *src;
  int             stride;
  int             tag; /* >=0 if async mfc_getl is in flight, -1 if ready */
} ref_patch_t;

/* Start fetching a uint16_t patch; fast path streams directly into dma_buf without wait or copy */
static void start_fetch_patch_u16(ref_patch_t *rp,
                                  uint16_t *dma_buf, uint16_t *clamp_buf, int buf_stride,
                                  mfc_list_element_t *lst, uint32_t tag,
                                  uint64_t plane_ea, int32_t plane_ls,
                                  int pw, int ph, int rx0, int ry0, int rw, int rh,
                                  int pad_l, int pad_t)
{
  const int rx1 = rx0 + rw - 1;
  const int ry1 = ry0 + rh - 1;

  if (rx0 >= 0 && ry0 >= 0 && rx1 < pw && ry1 < ph) {
    int byte_x0 = rx0 * 2;
    int byte_x1 = (rx1 + 1) * 2;
    int al_x0   = byte_x0 & ~15;
    int al_x1   = (byte_x1 + 15) & ~15;
    uint32_t row_bytes = (uint32_t)(al_x1 - al_x0);
    int skip_px = (byte_x0 - al_x0) >> 1;
    uint64_t row_ea0 = plane_ea + (int64_t)ry0 * plane_ls + (uint32_t)al_x0;

    if (((row_ea0 & 15u) == 0u) && ((plane_ls & 15) == 0) &&
        row_bytes <= (uint32_t)buf_stride * 2u) {
      for (int y = 0; y < rh; y++) {
        lst[y].notify = 0;
        lst[y].size   = row_bytes;
        lst[y].eal    = (uint32_t)(row_ea0 + (int64_t)y * plane_ls);
      }
      mfc_getl(dma_buf, row_ea0, lst, (uint32_t)rh * sizeof(mfc_list_element_t), tag, 0, 0);
      int dma_stride = (int)(row_bytes >> 1);
      rp->src    = dma_buf + pad_t * dma_stride + skip_px + pad_l;
      rp->stride = dma_stride;
      rp->tag    = (int)tag;
      return;
    }
  }

  /* Edge-clamped fallback: wait only on this tag if chroma sibling shares it */
  spu_dma_wait(tag);
  int cx0 = h264_clamp(rx0, 0, pw - 1);
  int cx1 = h264_clamp(rx1, 0, pw - 1);
  int byte_x0 = cx0 * 2;
  int byte_x1 = (cx1 + 1) * 2;
  int al_x0   = byte_x0 & ~15;

  for (int y = 0; y < rh; y++) {
    int cy = h264_clamp(ry0 + y, 0, ph - 1);
    if (y > 0 && cy == h264_clamp(ry0 + y - 1, 0, ph - 1)) {
      memcpy(clamp_buf + y * buf_stride, clamp_buf + (y - 1) * buf_stride, (size_t)rw * 2u);
      continue;
    }
    uint64_t ea = plane_ea + (int64_t)cy * plane_ls + (uint32_t)al_x0;
    uint8_t *raw = spu_dma_get_unaligned((uint8_t *)dma_buf, ea, (uint32_t)(byte_x1 - al_x0), tag);
    const uint16_t *sp = (const uint16_t *)(const void *)(raw + (byte_x0 - al_x0));
    uint16_t *dp = clamp_buf + y * buf_stride;
    for (int x = 0; x < rw; x++) {
      int cx = h264_clamp(rx0 + x, 0, pw - 1) - cx0;
      dp[x] = sp[cx];
    }
  }
  rp->src    = clamp_buf + pad_t * buf_stride + pad_l;
  rp->stride = buf_stride;
  rp->tag    = -1;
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

#ifdef __SPU__

/* ---------- SPU SIMD Vector Helpers ---------- */

static inline vec_ushort8 load_u16x8(const uint16_t *p)
{
  uintptr_t a = (uintptr_t)p;
  const vec_uchar16 *ap = (const vec_uchar16 *)(a & ~(uintptr_t)15u);
  const vec_uchar16 iota = { 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 };
  uint16_t b = (uint16_t)(a & 15u);
  vec_uchar16 pat = (vec_uchar16)spu_add((vec_ushort8)iota, spu_splats((uint16_t)(b * 0x0101u)));
  return (vec_ushort8)spu_shuffle(ap[0], ap[1], pat);
}

static inline vec_ushort8 load_u16x4(const uint16_t *p)
{
  const vec_ushort8 *ap = (const vec_ushort8 *)((uintptr_t)p & ~(uintptr_t)15u);
  if (((uintptr_t)p & 15u) == 0u)
    return *ap;
  return (vec_ushort8)spu_slqwbyte((vec_uchar16)(*ap), 8);
}

static inline void store_u16x4(uint16_t *d, vec_ushort8 v)
{
  vec_ushort8 *ap = (vec_ushort8 *)((uintptr_t)d & ~(uintptr_t)15u);
  if (((uintptr_t)d & 15u) == 0u) {
    const vec_uchar16 m_lo = { 0,0,0,0,0,0,0,0, 0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff };
    *ap = spu_sel(v, *ap, (vec_ushort8)m_lo);
  } else {
    const vec_uchar16 m_hi = { 0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff, 0,0,0,0,0,0,0,0 };
    const vec_uchar16 p_hi = { 16,17,18,19,20,21,22,23, 0,1,2,3,4,5,6,7 };
    *ap = spu_sel((vec_ushort8)spu_shuffle((vec_uchar16)v, (vec_uchar16)v, p_hi), *ap, (vec_ushort8)m_hi);
  }
}

static inline vec_ushort8 pack_eo_u16(vec_int4 ve, vec_int4 vo)
{
  const vec_uchar16 eo_pat = { 2,3, 18,19, 6,7, 22,23, 10,11, 26,27, 14,15, 30,31 };
  return (vec_ushort8)spu_shuffle((vec_uchar16)ve, (vec_uchar16)vo, eo_pat);
}

static inline vec_int4 clamp10_i4(vec_int4 v)
{
  const vec_int4 vlo = spu_splats(0);
  const vec_int4 vhi = spu_splats(1023);
  v = spu_sel(v, vhi, spu_cmpgt(v, vhi));
  return spu_sel(v, vlo, spu_cmpgt(vlo, v));
}

static inline vec_short8 clamp10_s8(vec_short8 v)
{
  const vec_short8 vlo = spu_splats((int16_t)0);
  const vec_short8 vhi = spu_splats((int16_t)1023);
  v = spu_sel(v, vhi, spu_cmpgt(v, vhi));
  return spu_sel(v, vlo, spu_cmpgt(vlo, v));
}

static inline vec_short8 tap6_s8_biased(vec_short8 xB, vec_short8 xA, vec_short8 x0,
                                          vec_short8 x1, vec_short8 x2, vec_short8 x3)
{
  vec_short8 s23 = spu_add(x0, x1);
  vec_short8 s14 = spu_add(xA, x2);
  vec_short8 s05 = spu_add(xB, x3);
  vec_short8 t20 = spu_add(spu_sl(s23, 4), spu_sl(s23, 2));
  vec_short8 t5  = spu_add(spu_sl(s14, 2), s14);
  return spu_add(spu_sub(t20, t5), s05);
}

/* Load 6 consecutive 8-wide windows xB..x3 from 3 aligned loads (3 subs + 5 const shufb) */
static inline void load_tap6_h_s8(const uint16_t *p, vec_short8 v512,
                                  vec_short8 *xB, vec_short8 *xA, vec_short8 *x0,
                                  vec_short8 *x1, vec_short8 *x2, vec_short8 *x3)
{
  uintptr_t a = (uintptr_t)p;
  const vec_uchar16 *ap = (const vec_uchar16 *)(a & ~(uintptr_t)15u);
  const vec_uchar16 iota = { 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 };
  uint16_t b = (uint16_t)(a & 15u);
  vec_uchar16 pat = (vec_uchar16)spu_add((vec_ushort8)iota, spu_splats((uint16_t)(b * 0x0101u)));
  vec_short8 w0 = spu_sub((vec_short8)ap[0], v512);
  vec_short8 w1 = spu_sub((vec_short8)ap[1], v512);
  vec_short8 w2 = spu_sub((vec_short8)ap[2], v512);
  vec_uchar16 lo = spu_shuffle((vec_uchar16)w0, (vec_uchar16)w1, pat);
  vec_uchar16 hi = spu_shuffle((vec_uchar16)w1, (vec_uchar16)w2, pat);
  const vec_uchar16 s2  = { 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17 };
  const vec_uchar16 s4  = { 4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 };
  const vec_uchar16 s6  = { 6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21 };
  const vec_uchar16 s8  = { 8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23 };
  const vec_uchar16 s10 = { 10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25 };
  *xB = (vec_short8)lo;
  *xA = (vec_short8)spu_shuffle(lo, hi, s2);
  *x0 = (vec_short8)spu_shuffle(lo, hi, s4);
  *x1 = (vec_short8)spu_shuffle(lo, hi, s6);
  *x2 = (vec_short8)spu_shuffle(lo, hi, s8);
  *x3 = (vec_short8)spu_shuffle(lo, hi, s10);
}

static inline vec_ushort8 pack_i32x4_u16(vec_int4 v)
{
  const vec_uchar16 pat = { 2,3, 6,7, 10,11, 14,15, 2,3, 6,7, 10,11, 14,15 };
  return (vec_ushort8)spu_shuffle((vec_uchar16)v, (vec_uchar16)v, pat);
}

static inline void transpose4x4_i4(vec_int4 *r0, vec_int4 *r1, vec_int4 *r2, vec_int4 *r3)
{
  const vec_uchar16 hi = { 0,1,2,3, 16,17,18,19, 4,5,6,7, 20,21,22,23 };
  const vec_uchar16 lo = { 8,9,10,11, 24,25,26,27, 12,13,14,15, 28,29,30,31 };
  vec_int4 t0 = (vec_int4)spu_shuffle((vec_uchar16)(*r0), (vec_uchar16)(*r2), hi);
  vec_int4 t1 = (vec_int4)spu_shuffle((vec_uchar16)(*r0), (vec_uchar16)(*r2), lo);
  vec_int4 t2 = (vec_int4)spu_shuffle((vec_uchar16)(*r1), (vec_uchar16)(*r3), hi);
  vec_int4 t3 = (vec_int4)spu_shuffle((vec_uchar16)(*r1), (vec_uchar16)(*r3), lo);
  *r0 = (vec_int4)spu_shuffle((vec_uchar16)t0, (vec_uchar16)t2, hi);
  *r1 = (vec_int4)spu_shuffle((vec_uchar16)t0, (vec_uchar16)t2, lo);
  *r2 = (vec_int4)spu_shuffle((vec_uchar16)t1, (vec_uchar16)t3, hi);
  *r3 = (vec_int4)spu_shuffle((vec_uchar16)t1, (vec_uchar16)t3, lo);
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
    /* Bias s by -512 -> x in [-512,511], tap6(x) in [-26614,26582] fits int16_t exactly */
    const vec_short8 v512 = spu_splats((int16_t)512);
    const vec_short8 v16  = spu_splats((int16_t)16);
    for (int y = 0; y < h; y++) {
      const uint16_t *s = src + y * src_s;
      uint16_t *d = dst + y * dst_s;
      for (int x = 0; x < w; x += 8) {
        vec_short8 xB, xA, x0, x1, x2, x3;
        load_tap6_h_s8(s + x - 2, v512, &xB, &xA, &x0, &x1, &x2, &x3);
        vec_short8 t = tap6_s8_biased(xB, xA, x0, x1, x2, x3);
        vec_short8 v = clamp10_s8(spu_add(spu_rlmaska(spu_add(t, v16), -5), v512));
        if (x + 8 <= w)
          *(vec_ushort8 *)(d + x) = (vec_ushort8)v;
        else
          store_u16x4(d + x, (vec_ushort8)v);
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
    const vec_short8 v512 = spu_splats((int16_t)512);
    const vec_short8 v16  = spu_splats((int16_t)16);
    for (int x = 0; x < w; x += 8) {
      const uint16_t *s = src + x - 2 * src_s;
      vec_short8 xB = spu_sub((vec_short8)load_u16x8(s), v512); s += src_s;
      vec_short8 xA = spu_sub((vec_short8)load_u16x8(s), v512); s += src_s;
      vec_short8 x0 = spu_sub((vec_short8)load_u16x8(s), v512); s += src_s;
      vec_short8 x1 = spu_sub((vec_short8)load_u16x8(s), v512); s += src_s;
      vec_short8 x2 = spu_sub((vec_short8)load_u16x8(s), v512); s += src_s;
      uint16_t *d = dst + x;
      for (int y = 0; y < h; y++) {
        vec_short8 x3 = spu_sub((vec_short8)load_u16x8(s), v512);
        vec_short8 t  = tap6_s8_biased(xB, xA, x0, x1, x2, x3);
        vec_short8 v  = clamp10_s8(spu_add(spu_rlmaska(spu_add(t, v16), -5), v512));
        if (x + 8 <= w)
          *(vec_ushort8 *)d = (vec_ushort8)v;
        else
          store_u16x4(d, (vec_ushort8)v);
        xB = xA; xA = x0; x0 = x1; x1 = x2; x2 = x3;
        s += src_s;
        d += dst_s;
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
    /* Stage 1: biased tap6(s - 512) = tap6(s) - 16384 fits int16_t directly */
    const vec_short8 v512s = spu_splats((int16_t)512);
    const vec_short8 v20   = spu_splats((int16_t)20);
    const vec_short8 vm5   = spu_splats((int16_t)-5);
    const vec_int4   v512  = spu_splats(512);
    (void)pad;
    for (int y = 0; y < h + 5; y++) {
      int16_t *t = tmp + y * 16;
      for (int x = 0; x < w; x += 8) {
        vec_short8 xB, xA, x0, x1, x2, x3;
        load_tap6_h_s8(s + x - 2, v512s, &xB, &xA, &x0, &x1, &x2, &x3);
        vec_short8 v = tap6_s8_biased(xB, xA, x0, x1, x2, x3);
        if (x + 8 <= w)
          *(vec_short8 *)(t + x) = v;
        else
          store_u16x4((uint16_t *)(t + x), (vec_ushort8)v);
      }
      s += src_s;
    }
    /* Stage 2: vertical 6-tap on biased int16_t rows; bias cancels cleanly: 16384*32/1024 = 512 */
    for (int y = 0; y < h; y++) {
      const int16_t *t = tmp + (y + 2) * 16;
      uint16_t *d = dst + y * dst_s;
      for (int x = 0; x < w; x += 8) {
        vec_short8 rB = *(const vec_short8 *)(t + x - 32);
        vec_short8 rA = *(const vec_short8 *)(t + x - 16);
        vec_short8 r0 = *(const vec_short8 *)(t + x +  0);
        vec_short8 r1 = *(const vec_short8 *)(t + x + 16);
        vec_short8 r2 = *(const vec_short8 *)(t + x + 32);
        vec_short8 r3 = *(const vec_short8 *)(t + x + 48);

        /* Even lanes (0,2,4,6) */
        vec_int4 eB = spu_rlmaska((vec_int4)rB, -16);
        vec_int4 eA = spu_rlmaska((vec_int4)rA, -16);
        vec_int4 e0 = spu_rlmaska((vec_int4)r0, -16);
        vec_int4 e1 = spu_rlmaska((vec_int4)r1, -16);
        vec_int4 e2 = spu_rlmaska((vec_int4)r2, -16);
        vec_int4 e3 = spu_rlmaska((vec_int4)r3, -16);
        vec_int4 ve = spu_add(spu_add(eB, e3), v512);
        ve = spu_madd((vec_short8)eA, vm5, ve);
        ve = spu_madd((vec_short8)e2, vm5, ve);
        ve = spu_madd((vec_short8)e0, v20, ve);
        ve = spu_madd((vec_short8)e1, v20, ve);
        ve = clamp10_i4(spu_add(spu_rlmaska(ve, -10), v512));

        /* Odd lanes (1,3,5,7): low 16 bits already in position for spu_madd */
        vec_int4 vo = spu_add(spu_add(spu_extend(rB), spu_extend(r3)), v512);
        vo = spu_madd(rA, vm5, vo);
        vo = spu_madd(r2, vm5, vo);
        vo = spu_madd(r0, v20, vo);
        vo = spu_madd(r1, v20, vo);
        vo = clamp10_i4(spu_add(spu_rlmaska(vo, -10), v512));

        vec_ushort8 out = pack_eo_u16(ve, vo);
        if (x + 8 <= w)
          *(vec_ushort8 *)(d + x) = out;
        else
          store_u16x4(d + x, out);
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
#ifdef __SPU__
  if ((w & 3) == 0 && w >= 4) {
    const vec_ushort8 v1 = spu_splats((uint16_t)1);
    for (int y = 0; y < h; y++) {
      const uint16_t *pa = a + y * a_s;
      const uint16_t *pb = b + y * b_s;
      uint16_t *pd = dst + y * dst_s;
      for (int x = 0; x < w; x += 8) {
        vec_ushort8 va = load_u16x8(pa + x);
        vec_ushort8 vb = load_u16x8(pb + x);
        vec_ushort8 vr = spu_rlmask(spu_add(spu_add(va, vb), v1), -1);
        if (x + 8 <= w)
          *(vec_ushort8 *)(pd + x) = vr;
        else
          store_u16x4(pd + x, vr);
      }
    }
    return;
  }
#endif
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
  uint16_t h1[16 * 16] __attribute__((aligned(16)));
  uint16_t h2[16 * 16] __attribute__((aligned(16)));
  int xy = mx_sub + (my_sub << 2);

  switch (xy) {
    case 0: /* 00 */
#ifdef __SPU__
      if ((w & 7) == 0 && w >= 8) {
        for (int y = 0; y < h; y++) {
          const uint16_t *s = src + y * src_s;
          uint16_t *d = dst + y * dst_s;
          for (int x = 0; x < w; x += 8)
            *(vec_ushort8 *)(d + x) = load_u16x8(s + x);
        }
        break;
      }
      if (w == 4) {
        for (int y = 0; y < h; y++)
          store_u16x4(dst + y * dst_s, load_u16x8(src + y * src_s));
        break;
      }
#endif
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
#ifdef __SPU__
    if (w == 8) {
      for (int y = 0; y < h; y++)
        *(vec_ushort8 *)(dst + y * dst_s) = load_u16x8(src + y * src_s);
      return;
    }
    if (w == 4) {
      for (int y = 0; y < h; y++)
        store_u16x4(dst + y * dst_s, load_u16x8(src + y * src_s));
      return;
    }
#endif
    for (int y = 0; y < h; y++)
      memcpy(dst + y * dst_s, src + y * src_s, (size_t)w * 2u);
    return;
  }

#ifdef __SPU__
  if ((w & 3) == 0 && w >= 4) {
    const vec_short8 vA = spu_splats((int16_t)A);
    const vec_short8 vB = spu_splats((int16_t)B);
    const vec_short8 vC = spu_splats((int16_t)C);
    const vec_short8 vD = spu_splats((int16_t)D);
    const vec_int4   v32 = spu_splats(32);
    for (int y = 0; y < h; y++) {
      const uint16_t *s0 = src + y * src_s;
      const uint16_t *s1 = s0 + src_s;
      uint16_t *d = dst + y * dst_s;
      for (int x = 0; x < w; x += 8) {
        vec_short8 r00 = (vec_short8)load_u16x8(s0 + x);
        vec_short8 r01 = (vec_short8)load_u16x8(s0 + x + 1);
        vec_short8 r10 = (vec_short8)load_u16x8(s1 + x);
        vec_short8 r11 = (vec_short8)load_u16x8(s1 + x + 1);

        vec_int4 ve = spu_madd((vec_short8)spu_rlmask((vec_uint4)r00, -16), vA,
                      spu_madd((vec_short8)spu_rlmask((vec_uint4)r01, -16), vB,
                      spu_madd((vec_short8)spu_rlmask((vec_uint4)r10, -16), vC,
                      spu_madd((vec_short8)spu_rlmask((vec_uint4)r11, -16), vD, v32))));
        vec_int4 vo = spu_madd(r00, vA,
                      spu_madd(r01, vB,
                      spu_madd(r10, vC,
                      spu_madd(r11, vD, v32))));
        vec_ushort8 out = pack_eo_u16(spu_rlmask(ve, -6), spu_rlmask(vo, -6));
        if (x + 8 <= w)
          *(vec_ushort8 *)(d + x) = out;
        else
          store_u16x4(d + x, out);
      }
    }
    return;
  }
#endif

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
#ifdef __SPU__
  if ((w & 3) == 0 && w >= 4) {
    const vec_short8 vw   = spu_splats((int16_t)weight);
    const vec_int4   voff = spu_splats(off);
    const int sh = -log2_denom;
    for (int y = 0; y < h; y++) {
      uint16_t *d = dst + y * dst_s;
      for (int x = 0; x < w; x += 8) {
        vec_short8 rd = (x + 8 <= w) ? *(const vec_short8 *)(d + x) : (vec_short8)load_u16x4(d + x);
        vec_int4 ve = clamp10_i4(spu_rlmaska(spu_madd((vec_short8)spu_rlmask((vec_uint4)rd, -16), vw, voff), sh));
        vec_int4 vo = clamp10_i4(spu_rlmaska(spu_madd(rd, vw, voff), sh));
        vec_ushort8 out = pack_eo_u16(ve, vo);
        if (x + 8 <= w)
          *(vec_ushort8 *)(d + x) = out;
        else
          store_u16x4(d + x, out);
      }
    }
    return;
  }
#endif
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
#ifdef __SPU__
  if ((w & 3) == 0 && w >= 4) {
    const vec_short8 vwd  = spu_splats((int16_t)wd);
    const vec_short8 vws  = spu_splats((int16_t)ws);
    const vec_int4   voff = spu_splats(off);
    const int nsh = -sh;
    for (int y = 0; y < h; y++) {
      uint16_t *d = dst + y * dst_s;
      const uint16_t *s = src + y * src_s;
      for (int x = 0; x < w; x += 8) {
        vec_short8 rd = (x + 8 <= w) ? *(const vec_short8 *)(d + x) : (vec_short8)load_u16x4(d + x);
        vec_short8 rs = (x + 8 <= w) ? *(const vec_short8 *)(s + x) : (vec_short8)load_u16x4(s + x);
        vec_int4 ve = clamp10_i4(spu_rlmaska(
                        spu_madd((vec_short8)spu_rlmask((vec_uint4)rs, -16), vws,
                                 spu_madd((vec_short8)spu_rlmask((vec_uint4)rd, -16), vwd, voff)), nsh));
        vec_int4 vo = clamp10_i4(spu_rlmaska(spu_madd(rs, vws, spu_madd(rd, vwd, voff)), nsh));
        vec_ushort8 out = pack_eo_u16(ve, vo);
        if (x + 8 <= w)
          *(vec_ushort8 *)(d + x) = out;
        else
          store_u16x4(d + x, out);
      }
    }
    return;
  }
#endif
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
#ifdef __SPU__
  const vec_int4 *in = (const vec_int4 *)in_blk;
  vec_int4 b0 = spu_insert(spu_extract(in[0], 0) + 32, in[0], 0);
  vec_int4 b1 = in[1];
  vec_int4 b2 = in[2];
  vec_int4 b3 = in[3];

  vec_int4 z0 = spu_add(b0, b2);
  vec_int4 z1 = spu_sub(b0, b2);
  vec_int4 z2 = spu_sub(spu_rlmaska(b1, -1), b3);
  vec_int4 z3 = spu_add(b1, spu_rlmaska(b3, -1));
  b0 = spu_add(z0, z3);
  b1 = spu_add(z1, z2);
  b2 = spu_sub(z1, z2);
  b3 = spu_sub(z0, z3);

  transpose4x4_i4(&b0, &b1, &b2, &b3);

  z0 = spu_add(b0, b2);
  z1 = spu_sub(b0, b2);
  z2 = spu_sub(spu_rlmaska(b1, -1), b3);
  z3 = spu_add(b1, spu_rlmaska(b3, -1));
  vec_int4 o0 = spu_rlmaska(spu_add(z0, z3), -6);
  vec_int4 o1 = spu_rlmaska(spu_add(z1, z2), -6);
  vec_int4 o2 = spu_rlmaska(spu_sub(z1, z2), -6);
  vec_int4 o3 = spu_rlmaska(spu_sub(z0, z3), -6);

  /* o0..o3 already match FFmpeg's transposed row layout dst[x + y*dst_s] */
  const vec_uchar16 u4 = { 0x80,0x80,0,1, 0x80,0x80,2,3, 0x80,0x80,4,5, 0x80,0x80,6,7 };
  vec_int4 d0 = (vec_int4)spu_shuffle((vec_uchar16)load_u16x4(dst + 0 * dst_s), (vec_uchar16)o0, u4);
  vec_int4 d1 = (vec_int4)spu_shuffle((vec_uchar16)load_u16x4(dst + 1 * dst_s), (vec_uchar16)o1, u4);
  vec_int4 d2 = (vec_int4)spu_shuffle((vec_uchar16)load_u16x4(dst + 2 * dst_s), (vec_uchar16)o2, u4);
  vec_int4 d3 = (vec_int4)spu_shuffle((vec_uchar16)load_u16x4(dst + 3 * dst_s), (vec_uchar16)o3, u4);

  store_u16x4(dst + 0 * dst_s, pack_i32x4_u16(clamp10_i4(spu_add(d0, o0))));
  store_u16x4(dst + 1 * dst_s, pack_i32x4_u16(clamp10_i4(spu_add(d1, o1))));
  store_u16x4(dst + 2 * dst_s, pack_i32x4_u16(clamp10_i4(spu_add(d2, o2))));
  store_u16x4(dst + 3 * dst_s, pack_i32x4_u16(clamp10_i4(spu_add(d3, o3))));
#else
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
#endif
}

static void h264_idct4_dc_add(uint16_t *dst, int dst_s, int32_t dc_raw)
{
  int32_t dc = (dc_raw + 32) >> 6;
#ifdef __SPU__
  const vec_int4 vdc = spu_splats(dc);
  const vec_uchar16 u4 = { 0x80,0x80,0,1, 0x80,0x80,2,3, 0x80,0x80,4,5, 0x80,0x80,6,7 };
  for (int y = 0; y < 4; y++) {
    uint16_t *d = dst + y * dst_s;
    vec_int4 dv = (vec_int4)spu_shuffle((vec_uchar16)load_u16x4(d), (vec_uchar16)vdc, u4);
    store_u16x4(d, pack_i32x4_u16(clamp10_i4(spu_add(dv, vdc))));
  }
#else
  for (int y = 0; y < 4; y++) {
    uint16_t *d = dst + y * dst_s;
    d[0] = h264_clip10(d[0] + dc);
    d[1] = h264_clip10(d[1] + dc);
    d[2] = h264_clip10(d[2] + dc);
    d[3] = h264_clip10(d[3] + dc);
  }
#endif
}

#ifdef __SPU__
static inline void idct8_butterfly(vec_int4 x[8])
{
  vec_int4 a0 = spu_add(x[0], x[4]);
  vec_int4 a2 = spu_sub(x[0], x[4]);
  vec_int4 a4 = spu_sub(spu_rlmaska(x[2], -1), x[6]);
  vec_int4 a6 = spu_add(spu_rlmaska(x[6], -1), x[2]);
  vec_int4 b0 = spu_add(a0, a6);
  vec_int4 b2 = spu_add(a2, a4);
  vec_int4 b4 = spu_sub(a2, a4);
  vec_int4 b6 = spu_sub(a0, a6);

  vec_int4 a1 = spu_sub(spu_sub(spu_sub(x[5], x[3]), x[7]), spu_rlmaska(x[7], -1));
  vec_int4 a3 = spu_sub(spu_sub(spu_add(x[1], x[7]), x[3]), spu_rlmaska(x[3], -1));
  vec_int4 a5 = spu_add(spu_add(spu_sub(x[7], x[1]), x[5]), spu_rlmaska(x[5], -1));
  vec_int4 a7 = spu_add(spu_add(spu_add(x[3], x[5]), x[1]), spu_rlmaska(x[1], -1));

  vec_int4 b1 = spu_add(spu_rlmaska(a7, -2), a1);
  vec_int4 b3 = spu_add(a3, spu_rlmaska(a5, -2));
  vec_int4 b5 = spu_sub(spu_rlmaska(a3, -2), a5);
  vec_int4 b7 = spu_sub(a7, spu_rlmaska(a1, -2));

  x[0] = spu_add(b0, b7);
  x[7] = spu_sub(b0, b7);
  x[1] = spu_add(b2, b5);
  x[6] = spu_sub(b2, b5);
  x[2] = spu_add(b4, b3);
  x[5] = spu_sub(b4, b3);
  x[3] = spu_add(b6, b1);
  x[4] = spu_sub(b6, b1);
}
#endif

static void h264_idct8_add(uint16_t *dst, int dst_s, const int32_t *in_blk)
{
#ifdef __SPU__
  const vec_int4 *in = (const vec_int4 *)in_blk;
  vec_int4 lo[8], hi[8];
  for (int r = 0; r < 8; r++) {
    lo[r] = in[r * 2 + 0];
    hi[r] = in[r * 2 + 1];
  }
  lo[0] = spu_insert(spu_extract(lo[0], 0) + 32, lo[0], 0);

  idct8_butterfly(lo);
  idct8_butterfly(hi);

  /* 8x8 transpose across four 4x4 quads */
  transpose4x4_i4(&lo[0], &lo[1], &lo[2], &lo[3]);
  transpose4x4_i4(&hi[4], &hi[5], &hi[6], &hi[7]);
  transpose4x4_i4(&lo[4], &lo[5], &lo[6], &lo[7]);
  transpose4x4_i4(&hi[0], &hi[1], &hi[2], &hi[3]);
  for (int r = 0; r < 4; r++) {
    vec_int4 t = lo[r + 4];
    lo[r + 4] = hi[r];
    hi[r] = t;
  }

  idct8_butterfly(lo);
  idct8_butterfly(hi);

  for (int r = 0; r < 8; r++) {
    lo[r] = spu_rlmaska(lo[r], -6);
    hi[r] = spu_rlmaska(hi[r], -6);
  }

  /* (lo[r], hi[r]) already match FFmpeg's transposed row layout dst[x + r*dst_s] */
  for (int r = 0; r < 8; r++) {
    vec_ushort8 *dp = (vec_ushort8 *)(dst + r * dst_s);
    vec_ushort8 d = *dp;
    vec_int4 de = (vec_int4)spu_rlmask((vec_uint4)d, -16);
    vec_int4 d_o = (vec_int4)spu_and((vec_uint4)d, spu_splats(0xFFFFu));
    /* lo[r] = cols 0..3, hi[r] = cols 4..7; interleave to even/odd via shuffles */
    const vec_uchar16 pe = { 0,1,2,3, 8,9,10,11, 16,17,18,19, 24,25,26,27 };
    const vec_uchar16 po = { 4,5,6,7, 12,13,14,15, 20,21,22,23, 28,29,30,31 };
    vec_int4 re = (vec_int4)spu_shuffle((vec_uchar16)lo[r], (vec_uchar16)hi[r], pe);
    vec_int4 ro = (vec_int4)spu_shuffle((vec_uchar16)lo[r], (vec_uchar16)hi[r], po);
    *dp = pack_eo_u16(clamp10_i4(spu_add(de, re)), clamp10_i4(spu_add(d_o, ro)));
  }
#else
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
#endif
}

static void h264_idct8_dc_add(uint16_t *dst, int dst_s, int32_t dc_raw)
{
  int32_t dc = (dc_raw + 32) >> 6;
#ifdef __SPU__
  const vec_int4 vdc = spu_splats(dc);
  const vec_uint4 vmask = spu_splats(0xFFFFu);
  for (int y = 0; y < 8; y++) {
    vec_ushort8 *dp = (vec_ushort8 *)(dst + y * dst_s);
    vec_ushort8 d = *dp;
    vec_int4 ve = clamp10_i4(spu_add((vec_int4)spu_rlmask((vec_uint4)d, -16), vdc));
    vec_int4 vo = clamp10_i4(spu_add((vec_int4)spu_and((vec_uint4)d, vmask), vdc));
    *dp = pack_eo_u16(ve, vo);
  }
#else
  for (int y = 0; y < 8; y++) {
    uint16_t *d = dst + y * dst_s;
    for (int x = 0; x < 8; x++)
      d[x] = h264_clip10(d[x] + dc);
  }
#endif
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
    for (int y = 0; y < 16; y++) ls_y[1 + y][H264_LS_ORIG_X - 1] = ls_left_y[y];
    for (int y = 0; y < 8; y++) {
      ls_cb[1 + y][H264_LS_ORIG_X - 1] = ls_left_cb[y];
      ls_cr[1 + y][H264_LS_ORIG_X - 1] = ls_left_cr[y];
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
    uint8_t *raw_y = spu_dma_get_unaligned_async((uint8_t *)ls_top_scr[0], ea_y,
                                                 (uint32_t)(byte_x1 - al_x0), TAG_TOP);

    int cx0 = (mb_x > 0) ? (mb_x * 8 - 1) : 0;
    int cx1 = (mb_x * 8 + 8 < cw) ? (mb_x * 8 + 7) : (cw - 1);
    int cbx0 = cx0 * 2, cbx1 = (cx1 + 1) * 2;
    int cal0 = cbx0 & ~15;
    uint64_t ea_cb = j->data_ea[1] + (int64_t)(mb_y * 8 - 1) * j->linesize[1] + (uint32_t)cal0;
    uint8_t *raw_cb = spu_dma_get_unaligned_async((uint8_t *)ls_top_scr[1], ea_cb,
                                                  (uint32_t)(cbx1 - cal0), TAG_TOP);
    uint64_t ea_cr = j->data_ea[2] + (int64_t)(mb_y * 8 - 1) * j->linesize[2] + (uint32_t)cal0;
    uint8_t *raw_cr = spu_dma_get_unaligned_async((uint8_t *)ls_top_scr[2], ea_cr,
                                                  (uint32_t)(cbx1 - cal0), TAG_TOP);
    spu_dma_wait(TAG_TOP);

    int dst_off = (mb_x > 0) ? (H264_LS_ORIG_X - 1) : H264_LS_ORIG_X;
    int cnt = x1 - x0 + 1;
    memcpy(&ls_y[0][dst_off], raw_y + (byte_x0 - al_x0), (size_t)cnt * 2u);

    int cdst = (mb_x > 0) ? (H264_LS_ORIG_X - 1) : H264_LS_ORIG_X;
    int ccnt = cx1 - cx0 + 1;
    memcpy(&ls_cb[0][cdst], raw_cb + (cbx0 - cal0), (size_t)ccnt * 2u);
    memcpy(&ls_cr[0][cdst], raw_cr + (cbx0 - cal0), (size_t)ccnt * 2u);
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

      uint16_t *mb_y_dst  = &ls_y[1][H264_LS_ORIG_X];
      uint16_t *mb_cb_dst = &ls_cb[1][H264_LS_ORIG_X];
      uint16_t *mb_cr_dst = &ls_cr[1][H264_LS_ORIG_X];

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

          ref_patch_t py0, pcb0, pcr0, py1, pcb1, pcr1;
          int smx0 = 0, smy0 = 0, cfx0 = 0, cfy0 = 0;
          int smx1 = 0, smy1 = 0, cfx1 = 0, cfy1 = 0;

          /* Issue all reference DMAs for L0 (and L1 if bi-pred) up front so MFC overlaps them */
          if (has_l0) {
            int mx = mb_x * 64 + x0 * 4 + pt.mv0x;
            int my = mb_y * 64 + y0 * 4 + pt.mv0y;
            int fmx = mx >> 2, fmy = my >> 2;
            smx0 = mx & 3; smy0 = my & 3;
            int pad_r = smx0 ? 3 : 0, pad_b = smy0 ? 3 : 0;
            int pad_l = smx0 ? 2 : 0, pad_t = smy0 ? 2 : 0;
            start_fetch_patch_u16(&py0, &ls_ref_dma_y[0][0][0], &ls_ref_y[0][0][0], H264_REF_Y_STRIDE,
                                  ls_get_lst_y[0], TAG_REF_Y0,
                                  ls_hdr.ref_ea[0][pt.ref0][0], ls_hdr.ref_ls[0],
                                  pw, ph, fmx - pad_l, fmy - pad_t, w + pad_l + pad_r, h + pad_t + pad_b,
                                  pad_l, pad_t);
            int cmx = mx >> 3, cmy = my >> 3;
            cfx0 = mx & 7; cfy0 = my & 7;
            start_fetch_patch_u16(&pcb0, &ls_ref_dma_c[0][0][0][0], &ls_ref_c[0][0][0][0], H264_REF_C_STRIDE,
                                  ls_get_lst_c[0][0], TAG_REF_C0,
                                  ls_hdr.ref_ea[0][pt.ref0][1], ls_hdr.ref_ls[1],
                                  cw, ch, cmx, cmy, cw_p + (cfx0 ? 1 : 0), ch_p + (cfy0 ? 1 : 0), 0, 0);
            start_fetch_patch_u16(&pcr0, &ls_ref_dma_c[0][1][0][0], &ls_ref_c[0][1][0][0], H264_REF_C_STRIDE,
                                  ls_get_lst_c[0][1], TAG_REF_C0,
                                  ls_hdr.ref_ea[0][pt.ref0][2], ls_hdr.ref_ls[1],
                                  cw, ch, cmx, cmy, cw_p + (cfx0 ? 1 : 0), ch_p + (cfy0 ? 1 : 0), 0, 0);
          }

          if (has_l1) {
            int mx = mb_x * 64 + x0 * 4 + pt.mv1x;
            int my = mb_y * 64 + y0 * 4 + pt.mv1y;
            int fmx = mx >> 2, fmy = my >> 2;
            smx1 = mx & 3; smy1 = my & 3;
            int pad_r = smx1 ? 3 : 0, pad_b = smy1 ? 3 : 0;
            int pad_l = smx1 ? 2 : 0, pad_t = smy1 ? 2 : 0;
            start_fetch_patch_u16(&py1, &ls_ref_dma_y[1][0][0], &ls_ref_y[1][0][0], H264_REF_Y_STRIDE,
                                  ls_get_lst_y[1], TAG_REF_Y1,
                                  ls_hdr.ref_ea[1][pt.ref1][0], ls_hdr.ref_ls[0],
                                  pw, ph, fmx - pad_l, fmy - pad_t, w + pad_l + pad_r, h + pad_t + pad_b,
                                  pad_l, pad_t);
            int cmx = mx >> 3, cmy = my >> 3;
            cfx1 = mx & 7; cfy1 = my & 7;
            start_fetch_patch_u16(&pcb1, &ls_ref_dma_c[1][0][0][0], &ls_ref_c[1][0][0][0], H264_REF_C_STRIDE,
                                  ls_get_lst_c[1][0], TAG_REF_C1,
                                  ls_hdr.ref_ea[1][pt.ref1][1], ls_hdr.ref_ls[1],
                                  cw, ch, cmx, cmy, cw_p + (cfx1 ? 1 : 0), ch_p + (cfy1 ? 1 : 0), 0, 0);
            start_fetch_patch_u16(&pcr1, &ls_ref_dma_c[1][1][0][0], &ls_ref_c[1][1][0][0], H264_REF_C_STRIDE,
                                  ls_get_lst_c[1][1], TAG_REF_C1,
                                  ls_hdr.ref_ea[1][pt.ref1][2], ls_hdr.ref_ls[1],
                                  cw, ch, cmx, cmy, cw_p + (cfx1 ? 1 : 0), ch_p + (cfy1 ? 1 : 0), 0, 0);
          }

          if (has_l0) {
            if (py0.tag >= 0) spu_dma_wait((uint32_t)py0.tag);
            mc_luma_qpel(dy, H264_LS_STRIDE_Y, py0.src, py0.stride, &ls_hv_tmp[0][0], w, h, smx0, smy0);
            if (pcb0.tag >= 0 || pcr0.tag >= 0) spu_dma_wait(TAG_REF_C0);
            mc_chroma_epel(dcb, H264_LS_STRIDE_C, pcb0.src, pcb0.stride, cw_p, ch_p, cfx0, cfy0);
            mc_chroma_epel(dcr, H264_LS_STRIDE_C, pcr0.src, pcr0.stride, cw_p, ch_p, cfx0, cfy0);
          }

          if (has_l1) {
            uint16_t *ty  = has_l0 ? &ls_tmp_y[0][0]  : dy;
            uint16_t *tcb = has_l0 ? &ls_tmp_cb[0][0] : dcb;
            uint16_t *tcr = has_l0 ? &ls_tmp_cr[0][0] : dcr;
            int tys  = has_l0 ? 16 : H264_LS_STRIDE_Y;
            int tcs  = has_l0 ? 8  : H264_LS_STRIDE_C;

            if (py1.tag >= 0) spu_dma_wait((uint32_t)py1.tag);
            mc_luma_qpel(ty, tys, py1.src, py1.stride, &ls_hv_tmp[0][0], w, h, smx1, smy1);
            if (pcb1.tag >= 0 || pcr1.tag >= 0) spu_dma_wait(TAG_REF_C1);
            mc_chroma_epel(tcb, tcs, pcb1.src, pcb1.stride, cw_p, ch_p, cfx1, cfy1);
            mc_chroma_epel(tcr, tcs, pcr1.src, pcr1.stride, cw_p, ch_p, cfx1, cfy1);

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

      /* Copy MB into outbound batch slot (mb_*_dst are 16-byte aligned) */
      for (int r = 0; r < 16; r++) {
        const vec_ushort8 *sp = (const vec_ushort8 *)(mb_y_dst + r * H264_LS_STRIDE_Y);
        vec_ushort8 *dp = (vec_ushort8 *)ls_out[out_buf][batch_n].y[r];
        dp[0] = sp[0];
        dp[1] = sp[1];
      }
      for (int r = 0; r < 8; r++) {
        *(vec_ushort8 *)ls_out[out_buf][batch_n].cb[r] = *(const vec_ushort8 *)(mb_cb_dst + r * H264_LS_STRIDE_C);
        *(vec_ushort8 *)ls_out[out_buf][batch_n].cr[r] = *(const vec_ushort8 *)(mb_cr_dst + r * H264_LS_STRIDE_C);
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
}

#include "h264_spu_pix.h"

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

      uint16_t *mb_y_dst  = &ly[1][H264_LS_ORIG_X];
      uint16_t *mb_cb_dst = &lcb[1][H264_LS_ORIG_X];
      uint16_t *mb_cr_dst = &lcr[1][H264_LS_ORIG_X];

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
          for (int y = 0; y < 16; y++) ly[1 + y][H264_LS_ORIG_X - 1] = cur_y[(mb_y * 16 + y) * ls_y_px + mb_x * 16 - 1];
          for (int y = 0; y < 8; y++) {
            lcb[1 + y][H264_LS_ORIG_X - 1] = cur_cb[(mb_y * 8 + y) * ls_c_px + mb_x * 8 - 1];
            lcr[1 + y][H264_LS_ORIG_X - 1] = cur_cr[(mb_y * 8 + y) * ls_c_px + mb_x * 8 - 1];
          }
        }
        if (mb_y > 0) {
          int x0 = (mb_x > 0) ? (mb_x * 16 - 1) : 0;
          int x1 = (mb_x * 16 + 32 < pw) ? (mb_x * 16 + 31) : (pw - 1);
          memcpy(&ly[0][mb_x > 0 ? (H264_LS_ORIG_X - 1) : H264_LS_ORIG_X], &cur_y[(mb_y * 16 - 1) * ls_y_px + x0], (size_t)(x1 - x0 + 1) * 2);
          int cx0 = (mb_x > 0) ? (mb_x * 8 - 1) : 0;
          int cx1 = (mb_x * 8 + 8 < cw) ? (mb_x * 8 + 7) : (cw - 1);
          memcpy(&lcb[0][mb_x > 0 ? (H264_LS_ORIG_X - 1) : H264_LS_ORIG_X], &cur_cb[(mb_y * 8 - 1) * ls_c_px + cx0], (size_t)(cx1 - cx0 + 1) * 2);
          memcpy(&lcr[0][mb_x > 0 ? (H264_LS_ORIG_X - 1) : H264_LS_ORIG_X], &cur_cr[(mb_y * 8 - 1) * ls_c_px + cx0], (size_t)(cx1 - cx0 + 1) * 2);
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
