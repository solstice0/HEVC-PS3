/*
 * Cell SPU SIMD 10-bit -> 8-bit 2x2 Bayer Dither Pack for spu_h264.elf
 *
 * Reuses h264_spu_rec_buf (2 x 8192 B) plus a small 8 KB dst scratch so
 * spu_h264.elf handles both H.264 recon and RSX 'CELL' packing standalone.
 *
 * Copyright (C) 2026 HEVC-PS3 Project
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 3 of the License, or
 * (at your option) any later version.
 */
#include <stdint.h>
#include <spu_intrinsics.h>

#include "h264_spu_job.h"
#include "../spu_hevc/spu_dma.h"

extern uint8_t h264_spu_rec_buf[2][8192] __attribute__((aligned(128)));
static uint8_t pk_dst_buf[2][4096] __attribute__((aligned(128)));

static void pack_row_10to8(const uint16_t *sp, uint8_t *dp, int w, int y)
{
  static const int16_t bayer2x2[2][2] = { { 0, 2 }, { 3, 1 } };
#if !defined(__SPU__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  const vec_uchar16 pack_pat = { 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30 };
#else
  const vec_uchar16 pack_pat = { 1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31 };
#endif
  const vec_ushort8 vmax = spu_splats((uint16_t)255);
  const int16_t *dr = bayer2x2[y & 1];
  const vec_short8 vd = { dr[0], dr[1], dr[0], dr[1], dr[0], dr[1], dr[0], dr[1] };

  int x = 0;
  if ((((uintptr_t)sp | (uintptr_t)dp) & 15u) == 0u) {
    for (; x + 16 <= w; x += 16) {
      vec_ushort8 p0 = spu_rlmask((vec_ushort8)spu_add(*(const vec_short8 *)(sp + x), vd), -2);
      vec_ushort8 p1 = spu_rlmask((vec_ushort8)spu_add(*(const vec_short8 *)(sp + x + 8), vd), -2);
      p0 = spu_sel(p0, vmax, spu_cmpgt(p0, vmax));
      p1 = spu_sel(p1, vmax, spu_cmpgt(p1, vmax));
      *(vec_uchar16 *)(dp + x) = spu_shuffle((vec_uchar16)p0, (vec_uchar16)p1, pack_pat);
    }
  }
  for (; x < w; x++) {
    int v = ((int)sp[x] + dr[x & 1]) >> 2;
    dp[x] = (uint8_t)(v > 255 ? 255 : v);
  }
}

static void pack_plane_10to8(uint64_t src_ea, int32_t src_ls,
                             uint64_t dst_ea, int32_t dst_ls,
                             int w, int y0, int y1)
{
  const uint32_t sb = (uint32_t)w * 2u;
  if (w <= 2048 && y0 < y1 &&
      ((src_ea | (uint32_t)src_ls | dst_ea | (uint32_t)dst_ls | (uint32_t)w) & 15u) == 0u) {
    uint32_t put_active = 0;
    int first_n = (y1 - y0 >= 2) ? 2 : 1;
    for (int k = 0; k < first_n; k++)
      spu_dma_get_async(h264_spu_rec_buf[0] + (uint32_t)k * sb, src_ea + (int64_t)(y0 + k) * src_ls, sb, 1);

    for (int y = y0, idx = 0; y < y1; y += 2, idx ^= 1) {
      int n = (y1 - y >= 2) ? 2 : 1;
      int nxt = idx ^ 1;
      spu_dma_wait((uint32_t)(1 + idx));
      if (y + 2 < y1) {
        int nn = (y1 - (y + 2) >= 2) ? 2 : 1;
        for (int k = 0; k < nn; k++)
          spu_dma_get_async(h264_spu_rec_buf[nxt] + (uint32_t)k * sb,
                            src_ea + (int64_t)(y + 2 + k) * src_ls, sb, (uint32_t)(1 + nxt));
      }
      if (put_active & (1u << (3 + idx))) {
        spu_dma_wait((uint32_t)(3 + idx));
        put_active &= ~(1u << (3 + idx));
      }
      for (int k = 0; k < n; k++)
        pack_row_10to8((const uint16_t *)(const void *)(h264_spu_rec_buf[idx] + (uint32_t)k * sb),
                       pk_dst_buf[idx] + (uint32_t)k * (uint32_t)w, w, y + k);
      for (int k = 0; k < n; k++)
        spu_dma_put_async(pk_dst_buf[idx] + (uint32_t)k * (uint32_t)w,
                          dst_ea + (int64_t)(y + k) * dst_ls, (uint32_t)w, (uint32_t)(3 + idx));
      put_active |= (1u << (3 + idx));
    }
    spu_dma_wait_mask(put_active);
    return;
  }

  for (int y = y0; y < y1; y++) {
    uint8_t *raw = spu_dma_get_unaligned(h264_spu_rec_buf[0], src_ea + (int64_t)y * src_ls, sb, SPU_DMA_TAG);
    pack_row_10to8((const uint16_t *)(const void *)raw, pk_dst_buf[0], w, y);
    spu_dma_put_unaligned(pk_dst_buf[1], dst_ea + (int64_t)y * dst_ls, pk_dst_buf[0], (uint32_t)w, SPU_DMA_TAG);
  }
}

static void pack_plane_copy8(uint64_t src_ea, int32_t src_ls,
                             uint64_t dst_ea, int32_t dst_ls,
                             int w, int y0, int y1)
{
  const uint32_t wb = (uint32_t)w;
  if (wb <= 4096u && y0 < y1 &&
      ((src_ea | (uint32_t)src_ls | dst_ea | (uint32_t)dst_ls | wb) & 15u) == 0u) {
    uint32_t put_active = 0;
    int first_n = (y1 - y0 >= 2) ? 2 : 1;
    for (int k = 0; k < first_n; k++)
      spu_dma_get_async(h264_spu_rec_buf[0] + (uint32_t)k * wb,
                        src_ea + (int64_t)(y0 + k) * src_ls, wb, 1);

    for (int y = y0, idx = 0; y < y1; y += 2, idx ^= 1) {
      int n = (y1 - y >= 2) ? 2 : 1;
      int nxt = idx ^ 1;
      spu_dma_wait((uint32_t)(1 + idx));
      if (y + 2 < y1) {
        int nn = (y1 - (y + 2) >= 2) ? 2 : 1;
        for (int k = 0; k < nn; k++)
          spu_dma_get_async(h264_spu_rec_buf[nxt] + (uint32_t)k * wb,
                            src_ea + (int64_t)(y + 2 + k) * src_ls, wb, (uint32_t)(1 + nxt));
      }
      if (put_active & (1u << (3 + idx))) {
        spu_dma_wait((uint32_t)(3 + idx));
        put_active &= ~(1u << (3 + idx));
      }
      for (int k = 0; k < n; k++)
        spu_dma_put_async(h264_spu_rec_buf[idx] + (uint32_t)k * wb,
                          dst_ea + (int64_t)(y + k) * dst_ls, wb, (uint32_t)(3 + idx));
      put_active |= (1u << (3 + idx));
    }
    spu_dma_wait_mask(put_active);
    return;
  }

  for (int y = y0; y < y1; y++) {
    uint8_t *raw = spu_dma_get_unaligned(h264_spu_rec_buf[0], src_ea + (int64_t)y * src_ls, wb, SPU_DMA_TAG);
    spu_dma_put_unaligned(pk_dst_buf[1], dst_ea + (int64_t)y * dst_ls, raw, wb, SPU_DMA_TAG);
  }
}

void h264_spu_pack_rsx(const h264_spu_job_t *j)
{
  int w = (int)j->width;
  int y0 = (int)j->row_start;
  int y1 = (int)j->row_end;
  if (y0 >= y1)
    return;
  int cw = w >> 1, cy0 = y0 >> 1, cy1 = (y1 + 1) >> 1;
  if (j->bit_depth == 8u) {
    pack_plane_copy8(j->data_ea[0], j->linesize[0], j->dst_ea[0], j->dst_pitch[0], w, y0, y1);
    if (cy0 < cy1) {
      pack_plane_copy8(j->data_ea[1], j->linesize[1], j->dst_ea[1], j->dst_pitch[1], cw, cy0, cy1);
      pack_plane_copy8(j->data_ea[2], j->linesize[2], j->dst_ea[2], j->dst_pitch[2], cw, cy0, cy1);
    }
    return;
  }
  pack_plane_10to8(j->data_ea[0], j->linesize[0], j->dst_ea[0], j->dst_pitch[0], w, y0, y1);
  if (cy0 < cy1) {
    pack_plane_10to8(j->data_ea[1], j->linesize[1], j->dst_ea[1], j->dst_pitch[1], cw, cy0, cy1);
    pack_plane_10to8(j->data_ea[2], j->linesize[2], j->dst_ea[2], j->dst_pitch[2], cw, cy0, cy1);
  }
}
