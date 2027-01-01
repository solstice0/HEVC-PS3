/*
 * PlayStation 3 Cell SPU H.264 High 10 Offload Pool Manager (PPU Side)
 *
 * Manages 1 dedicated CABAC SPE (SPE 0, spu_h264_cabac.elf) and up to 5
 * wavefront Pixel+Deblock+Pack SPEs (SPEs 1..5, spu_h264.elf) running
 * concurrently over a 2 MB power-of-2 main-RAM ring.
 *
 * Copyright (C) 2026 HEVC-PS3 Project
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 3 of the License, or
 * (at your option) any later version.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <malloc.h>

#include <sys/spu.h>
#include <sys/event_queue.h>

#include "main.h"
#include "ps3_h264_spu.h"

#define H264_SPU_GROUP_PRIO  100
#define H264_MAX_ROWS        128u
#define H264_UNFILT_ROW_SZ   8192u
#define H264_NB_ROW_SZ       (128u * 64u)

extern const uint8_t spu_h264_elf[];
extern const uint32_t spu_h264_elf_size;
extern const uint8_t spu_h264_cabac_elf[];
extern const uint32_t spu_h264_cabac_elf_size;

struct ps3_h264_spu_pool {
  int                     num_spes;
  sysSpuImage             image;
  sysSpuImage             cabac_image;
  sys_spu_group_t         group;
  sys_spu_thread_t        threads[H264_SPU_MAX_SPES];
  sys_event_queue_t       event_q;
  int                     image_loaded;
  int                     cabac_image_loaded;
  int                     event_q_created;
  int                     group_created;
  int                     thread_init[H264_SPU_MAX_SPES];
  int                     thread_conn[H264_SPU_MAX_SPES];
  int                     started;
  uint32_t                seq;

  h264_spu_job_t         *jobs;
  h264_spu_pix_hdr_t     *pix_hdr;
  h264_cabac_job_t       *cabac_job;
  h264_cabac_ctrl_t      *cabac_ctrl;
  h264_cabac_row_entry_t *cabac_row_tab;
  uint32_t               *row_prog;
  uint8_t                *cabac_ring;
  uint8_t                *row_unfilt;
  uint8_t                *row_nb;
  uint32_t                err_logs;
};

static inline uint64_t ptr_to_ea(const void *p)
{
  return (uint64_t)(uintptr_t)p;
}

static void stop_group(ps3_h264_spu_pool_t *pool)
{
  if (pool->started) {
    for (int i = 0; i < pool->num_spes; i++) {
      if (pool->thread_init[i]) {
        sysSpuThreadWriteMb(pool->threads[i], 0);
        sysSpuThreadWriteMb(pool->threads[i], 0);
      }
    }
    u32 cause = 0, status = 0;
    sysSpuThreadGroupJoin(pool->group, &cause, &status);
    pool->started = 0;
  }

  for (int i = 0; i < pool->num_spes; i++) {
    if (pool->thread_conn[i]) {
      sysSpuThreadDisconnectEvent(pool->threads[i], SPU_THREAD_EVENT_USER, H264_SPU_EVENT_PORT);
      pool->thread_conn[i] = 0;
    }
    pool->thread_init[i] = 0;
  }

  if (pool->group_created) {
    sysSpuThreadGroupDestroy(pool->group);
    pool->group_created = 0;
  }
  pool->num_spes = 0;
}

ps3_h264_spu_pool_t *ps3_h264_spu_create(int max_spes)
{
  if (max_spes <= 0 || max_spes > H264_SPU_MAX_SPES)
    max_spes = H264_SPU_MAX_SPES;

  sysSpuInitialize(H264_SPU_MAX_SPES, 0);

  ps3_h264_spu_pool_t *pool = calloc(1, sizeof(*pool));
  if (pool == NULL)
    return NULL;

  pool->jobs          = memalign(128, (size_t)H264_SPU_MAX_SPES * sizeof(h264_spu_job_t));
  pool->pix_hdr       = memalign(128, sizeof(h264_spu_pix_hdr_t));
  pool->cabac_job     = memalign(128, sizeof(h264_cabac_job_t));
  pool->cabac_ctrl    = memalign(128, sizeof(h264_cabac_ctrl_t));
  pool->cabac_row_tab = memalign(128, H264_MAX_ROWS * sizeof(h264_cabac_row_entry_t));
  pool->row_prog      = memalign(128, (H264_MAX_ROWS + 2u) * 128u);
  pool->cabac_ring    = memalign(128, H264_CABAC_RING_BYTES);
  pool->row_unfilt    = memalign(128, H264_MAX_ROWS * H264_UNFILT_ROW_SZ);
  pool->row_nb        = memalign(128, H264_MAX_ROWS * H264_NB_ROW_SZ);

  if (!pool->jobs || !pool->pix_hdr || !pool->cabac_job || !pool->cabac_ctrl ||
      !pool->cabac_row_tab || !pool->row_prog || !pool->cabac_ring ||
      !pool->row_unfilt || !pool->row_nb) {
    TRACE(TRACE_ERROR, "PS3_H264", "Failed to allocate SPU buffers");
    ps3_h264_spu_destroy(pool);
    return NULL;
  }

  if (sysSpuImageImport(&pool->image, spu_h264_elf, SPU_IMAGE_TYPE_USER) != 0) {
    TRACE(TRACE_ERROR, "PS3_H264", "sysSpuImageImport(spu_h264) failed (%u bytes)", spu_h264_elf_size);
    ps3_h264_spu_destroy(pool);
    return NULL;
  }
  pool->image_loaded = 1;

  if (sysSpuImageImport(&pool->cabac_image, spu_h264_cabac_elf, SPU_IMAGE_TYPE_USER) != 0) {
    TRACE(TRACE_ERROR, "PS3_H264", "sysSpuImageImport(spu_h264_cabac) failed (%u bytes)",
          spu_h264_cabac_elf_size);
    ps3_h264_spu_destroy(pool);
    return NULL;
  }
  pool->cabac_image_loaded = 1;

  sys_event_queue_attr_t q_attr;
  memset(&q_attr, 0, sizeof(q_attr));
  q_attr.attr_protocol = SYS_EVENT_QUEUE_FIFO;
  q_attr.type          = SYS_EVENT_QUEUE_PPU;
  memcpy(q_attr.name, "h264sq", 7);

  if (sysEventQueueCreate(&pool->event_q, &q_attr, SYS_EVENT_QUEUE_KEY_LOCAL, 32) != 0) {
    TRACE(TRACE_ERROR, "PS3_H264", "sysEventQueueCreate failed");
    ps3_h264_spu_destroy(pool);
    return NULL;
  }
  pool->event_q_created = 1;

  static const char grp_name[] = "h264_spu";
  sysSpuThreadGroupAttribute grp_attr;
  memset(&grp_attr, 0, sizeof(grp_attr));
  grp_attr.nsize = sizeof(grp_name);
  grp_attr.name  = grp_name;
  grp_attr.type  = SPU_THREAD_GROUP_TYPE_NORMAL;

  int n_spes = max_spes;
  while (n_spes >= 2) {
    if (sysSpuThreadGroupCreate(&pool->group, (u32)n_spes, H264_SPU_GROUP_PRIO, &grp_attr) == 0) {
      pool->group_created = 1;
      break;
    }
    n_spes--;
  }
  if (!pool->group_created) {
    TRACE(TRACE_ERROR, "PS3_H264", "sysSpuThreadGroupCreate failed");
    ps3_h264_spu_destroy(pool);
    return NULL;
  }
  pool->num_spes = n_spes;

  for (int i = 0; i < n_spes; i++) {
    static const char *const thr_names[H264_SPU_MAX_SPES] = {
      "h264_c0", "h264_p1", "h264_p2", "h264_p3", "h264_p4", "h264_p5"
    };
    sysSpuThreadAttribute thr_attr;
    sysSpuThreadArgument  thr_arg;
    memset(&thr_attr, 0, sizeof(thr_attr));
    memset(&thr_arg, 0, sizeof(thr_arg));
    thr_attr.name   = thr_names[i];
    thr_attr.nsize  = 8;
    thr_attr.option = SPU_THREAD_ATTR_DEC_SYNC_TB_ENABLE;

    sysSpuImage *img = (i == 0) ? &pool->cabac_image : &pool->image;
    if (sysSpuThreadInitialize(&pool->threads[i], pool->group, (u32)i,
                               img, &thr_attr, &thr_arg) != 0 ||
        sysSpuThreadConnectEvent(pool->threads[i], pool->event_q,
                                 SPU_THREAD_EVENT_USER, H264_SPU_EVENT_PORT) != 0) {
      TRACE(TRACE_ERROR, "PS3_H264", "SPU thread init/connect(%d) failed", i);
      ps3_h264_spu_destroy(pool);
      return NULL;
    }
    pool->thread_init[i] = 1;
    pool->thread_conn[i] = 1;
  }

  if (sysSpuThreadGroupStart(pool->group) != 0) {
    TRACE(TRACE_ERROR, "PS3_H264", "sysSpuThreadGroupStart failed");
    ps3_h264_spu_destroy(pool);
    return NULL;
  }
  pool->started = 1;

  TRACE(TRACE_INFO, "PS3_H264",
        "Initialized 1 CABAC + %d Pixel SPEs (cabac=%uB pixel=%uB ring=%uKB)",
        pool->num_spes - 1, spu_h264_cabac_elf_size, spu_h264_elf_size,
        H264_CABAC_RING_BYTES >> 10);
  return pool;
}

void ps3_h264_spu_destroy(ps3_h264_spu_pool_t *pool)
{
  if (pool == NULL)
    return;

  stop_group(pool);
  if (pool->event_q_created)
    sysEventQueueDestroy(pool->event_q, 0);
  if (pool->cabac_image_loaded)
    sysSpuImageClose(&pool->cabac_image);
  if (pool->image_loaded)
    sysSpuImageClose(&pool->image);

  free(pool->row_nb);
  free(pool->row_unfilt);
  free(pool->cabac_ring);
  free(pool->row_prog);
  free(pool->cabac_row_tab);
  free(pool->cabac_ctrl);
  free(pool->cabac_job);
  free(pool->pix_hdr);
  free(pool->jobs);
  free(pool);
}

int ps3_h264_spu_active_count(const ps3_h264_spu_pool_t *pool)
{
  return (pool && pool->started) ? pool->num_spes : 0;
}

int ps3_h264_spu_decode_slice(ps3_h264_spu_pool_t *pool,
                              const ps3_h264_full_slice_desc_t *d,
                              uint32_t *out_cabac_ticks,
                              uint32_t *out_pix_ticks,
                              uint32_t *out_ring_bytes)
{
  if (pool == NULL || !pool->started || pool->num_spes < 2 || d == NULL ||
      d->cabac_data == NULL || d->cabac_bytes == 0u ||
      d->mb_h <= 0 || d->mb_h > (int32_t)H264_MAX_ROWS)
    return -1;

  int n_pix = pool->num_spes - 1;
  if (n_pix > d->mb_h)
    n_pix = d->mb_h;

  memset(pool->cabac_ctrl, 0, sizeof(*pool->cabac_ctrl));
  memset(pool->cabac_row_tab, 0, (size_t)d->mb_h * sizeof(h264_cabac_row_entry_t));
  memset(pool->row_prog, 0, (size_t)d->mb_h * 128u);

  uintptr_t raw = (uintptr_t)d->cabac_data;
  uintptr_t aligned = raw & ~(uintptr_t)15u;
  uint32_t off = (uint32_t)(raw - aligned);
  uint32_t dma_bytes = (off + d->cabac_bytes + 32u + 15u) & ~15u;

  h264_cabac_job_t *cj = pool->cabac_job;
  memset(cj, 0, sizeof(*cj));
  cj->slice_type           = d->slice_type;
  cj->slice_qp             = d->slice_qp;
  cj->cabac_init_idc       = d->cabac_init_idc;
  cj->num_ref_idx_l0       = d->num_ref[0];
  cj->num_ref_idx_l1       = d->num_ref[1];
  cj->transform_8x8_mode   = d->transform_8x8_mode;
  cj->direct_8x8_inference = d->direct_8x8_inference;
  cj->mb_width             = d->mb_w;
  cj->mb_height            = d->mb_h;
  cj->bit_depth            = d->bit_depth;
  cj->data_off             = off;
  cj->data_bytes           = d->cabac_bytes;
  cj->dma_bytes            = dma_bytes;
  cj->ring_bytes           = H264_CABAC_RING_BYTES;
  cj->data_ea              = (uint64_t)aligned;
  cj->ring_ea              = ptr_to_ea(pool->cabac_ring);
  cj->ctrl_ea              = ptr_to_ea(pool->cabac_ctrl);
  cj->row_tab_ea           = ptr_to_ea(pool->cabac_row_tab);
  cj->row_prog_ea          = ptr_to_ea(pool->row_prog);

  h264_spu_pix_hdr_t *ph = pool->pix_hdr;
  memset(ph, 0, sizeof(*ph));
  ph->slice_type           = d->slice_type;
  ph->mb_w                 = d->mb_w;
  ph->mb_h                 = d->mb_h;
  ph->width                = d->width;
  ph->height               = d->height;
  ph->bit_depth            = d->bit_depth;
  ph->num_ref[0]           = d->num_ref[0];
  ph->num_ref[1]           = d->num_ref[1];
  ph->direct_spatial       = d->direct_spatial;
  ph->direct_8x8_inference = d->direct_8x8_inference;
  ph->transform_8x8_mode   = d->transform_8x8_mode;
  ph->enable_deblock       = d->enable_deblock;
  ph->alpha_offset         = d->alpha_offset;
  ph->beta_offset          = d->beta_offset;
  ph->x264_build_gt33      = d->x264_build_gt33;
  ph->write_col            = d->write_col;
  ph->use_weight           = d->use_weight;
  ph->use_weight_chroma    = d->use_weight_chroma;
  ph->luma_log2_denom      = d->luma_log2_denom;
  ph->chroma_log2_denom    = d->chroma_log2_denom;
  ph->ref_ls[0]            = d->ref_ls[0];
  ph->ref_ls[1]            = d->ref_ls[1];
  ph->cur_ls[0]            = d->cur_ls[0];
  ph->cur_ls[1]            = d->cur_ls[1];
  ph->mb_stride            = d->mb_stride;
  ph->b_stride             = d->b_stride;
  ph->col_present          = d->col_present;
  ph->col_long_term        = d->col_long_term;
  ph->col_mb_stride        = d->col_mb_stride;
  ph->col_b_stride         = d->col_b_stride;
  ph->ring_bytes           = H264_CABAC_RING_BYTES;
  memcpy(ph->ref_ea,            d->ref_ea,            sizeof(ph->ref_ea));
  memcpy(ph->ref_id,            d->ref_id,            sizeof(ph->ref_id));
  memcpy(ph->luma_weight,       d->luma_weight,       sizeof(ph->luma_weight));
  memcpy(ph->chroma_weight,     d->chroma_weight,     sizeof(ph->chroma_weight));
  memcpy(ph->implicit_weight,   d->implicit_weight,   sizeof(ph->implicit_weight));
  memcpy(ph->dist_scale_factor, d->dist_scale_factor, sizeof(ph->dist_scale_factor));
  memcpy(ph->map_col_to_list0,  d->map_col_to_list0,  sizeof(ph->map_col_to_list0));
  ph->col_mb_type_ea = d->col_mb_type_ea;
  ph->col_mv_ea[0]   = d->col_mv_ea[0];
  ph->col_mv_ea[1]   = d->col_mv_ea[1];
  ph->col_ref_ea[0]  = d->col_ref_ea[0];
  ph->col_ref_ea[1]  = d->col_ref_ea[1];
  ph->cur_data_ea[0] = d->cur_data_ea[0];
  ph->cur_data_ea[1] = d->cur_data_ea[1];
  ph->cur_data_ea[2] = d->cur_data_ea[2];
  ph->cur_mb_type_ea = d->cur_mb_type_ea;
  ph->cur_mv_ea[0]   = d->cur_mv_ea[0];
  ph->cur_mv_ea[1]   = d->cur_mv_ea[1];
  ph->cur_ref_ea[0]  = d->cur_ref_ea[0];
  ph->cur_ref_ea[1]  = d->cur_ref_ea[1];
  ph->ring_ea        = ptr_to_ea(pool->cabac_ring);
  ph->row_tab_ea     = ptr_to_ea(pool->cabac_row_tab);
  ph->row_prog_ea    = ptr_to_ea(pool->row_prog);
  ph->row_unfilt_ea  = ptr_to_ea(pool->row_unfilt);
  ph->row_nb_ea      = ptr_to_ea(pool->row_nb);
  memcpy(ph->scaling_matrix4, d->scaling_matrix4, sizeof(ph->scaling_matrix4));
  memcpy(ph->scaling_matrix8, d->scaling_matrix8, sizeof(ph->scaling_matrix8));
  memcpy(ph->chroma_qp_table, d->chroma_qp_table, sizeof(ph->chroma_qp_table));

  uint32_t seq = ++pool->seq;
  if ((seq & 0xFFFFu) == 0u)
    seq = ++pool->seq;

  h264_spu_job_t *j0 = &pool->jobs[0];
  memset(j0, 0, sizeof(*j0));
  j0->seq    = seq;
  j0->cmd    = H264_SPU_CMD_CABAC;
  j0->hdr_ea = ptr_to_ea(cj);

  for (int i = 0; i < n_pix; i++) {
    h264_spu_job_t *jp = &pool->jobs[1 + i];
    memset(jp, 0, sizeof(*jp));
    jp->seq       = seq;
    jp->cmd       = H264_SPU_CMD_PIX_ROWS;
    jp->row_start = (uint32_t)i;
    jp->row_step  = (uint32_t)n_pix;
    jp->hdr_ea    = ptr_to_ea(ph);
    jp->rec_ea    = ptr_to_ea(pool->cabac_ctrl); /* abort word location */
  }

  __asm__ volatile("sync" ::: "memory");

  for (int i = 0; i < 1 + n_pix; i++) {
    uint64_t ea = ptr_to_ea(&pool->jobs[i]);
    sysSpuThreadWriteMb(pool->threads[i], (u32)(ea >> 32));
    sysSpuThreadWriteMb(pool->threads[i], (u32)(ea & 0xFFFFFFFFu));
  }

  int rc = 0;
  uint32_t cabac_st = 0, pix_st = 0;
  uint32_t cabac_ticks = 0, max_pix_ticks = 0;
  int rem = 1 + n_pix;
  while (rem > 0) {
    sys_event_t ev;
    if (sysEventQueueReceive(pool->event_q, &ev, 5000000ULL) != 0) {
      TRACE(TRACE_ERROR, "PS3_H264", "Full SPU slice timeout (%d/%d left)", rem, 1 + n_pix);
      pool->cabac_ctrl->abort = 1u;
      __asm__ volatile("sync" ::: "memory");
      rc = -1;
      break;
    }
    uint32_t ev_st = (uint32_t)(ev.data_2 & 0xFFu);
    uint32_t ev_t  = (uint32_t)ev.data_3;
    if (ev.data_1 == (uint64_t)pool->threads[0]) {
      cabac_ticks = ev_t;
      if (ev_st != 0u) {
        cabac_st = ev_st;
        rc = (int)ev_st;
      }
    } else {
      if (ev_t > max_pix_ticks)
        max_pix_ticks = ev_t;
      if (ev_st != 0u) {
        pix_st = ev_st;
        if (rc == 0)
          rc = (int)ev_st;
      }
    }
    rem--;
  }

  __asm__ volatile("sync" ::: "memory");
  if (rc != 0 && pool->err_logs < 8u) {
    TRACE(TRACE_INFO, "PS3_H264", "Full SPU slice err: cabac=%u pix=%u (mbs=%u wr=%u)",
          cabac_st, pix_st, pool->cabac_ctrl->mbs, pool->cabac_ctrl->wr_bytes);
    pool->err_logs++;
  }
  if (out_cabac_ticks) *out_cabac_ticks = cabac_ticks;
  if (out_pix_ticks)   *out_pix_ticks   = max_pix_ticks;
  if (out_ring_bytes)  *out_ring_bytes  = pool->cabac_ctrl->wr_bytes;
  return rc;
}

void ps3_h264_spu_pack_rsx(ps3_h264_spu_pool_t *pool,
                           uint32_t width, uint32_t height, uint32_t bit_depth,
                           uint8_t *const src_data[3], const int32_t src_linesize[3],
                           uint8_t *const dst_data[3], const int32_t dst_pitch[3])
{
  if (pool == NULL || !pool->started || pool->num_spes < 2 || height == 0)
    return;

  uint32_t pairs = height >> 1;
  int n_spes = pool->num_spes - 1;
  if (pairs == 0)
    n_spes = 1;
  else if ((uint32_t)n_spes > pairs)
    n_spes = (int)pairs;

  uint32_t seq = ++pool->seq;
  if ((seq & 0xFFFFu) == 0u)
    seq = ++pool->seq;
  for (int i = 0; i < n_spes; i++) {
    h264_spu_job_t *j = &pool->jobs[1 + i];
    memset(j, 0, sizeof(*j));
    j->seq       = seq;
    j->cmd       = H264_SPU_CMD_PACK_RSX;
    j->width     = width;
    j->height    = height;
    j->bit_depth = bit_depth;
    j->row_start = ((uint32_t)i * pairs / (uint32_t)n_spes) << 1;
    j->row_end   = (i == n_spes - 1) ? height
                   : (((uint32_t)(i + 1) * pairs / (uint32_t)n_spes) << 1);
    for (int c = 0; c < 3; c++) {
      j->data_ea[c]   = src_data[c] ? ptr_to_ea(src_data[c]) : 0ULL;
      j->linesize[c]  = src_linesize[c];
      j->dst_ea[c]    = dst_data[c] ? ptr_to_ea(dst_data[c]) : 0ULL;
      j->dst_pitch[c] = dst_pitch[c];
    }
  }

  __asm__ volatile("sync" ::: "memory");

  for (int i = 0; i < n_spes; i++) {
    uint64_t ea = ptr_to_ea(&pool->jobs[1 + i]);
    sysSpuThreadWriteMb(pool->threads[1 + i], (u32)(ea >> 32));
    sysSpuThreadWriteMb(pool->threads[1 + i], (u32)(ea & 0xFFFFFFFFu));
  }

  for (int i = 0; i < n_spes; i++) {
    sys_event_t ev;
    if (sysEventQueueReceive(pool->event_q, &ev, 5000000ULL) != 0)
      break;
  }

  __asm__ volatile("sync" ::: "memory");
}
