/*
 * PlayStation 3 Cell SPU H.264 High 10 Offload Pool Manager (PPU Side)
 *
 * Manages a single group of up to 6 SPEs running spu_h264.elf for both
 * wavefront MB-row reconstruction (H264_SPU_CMD_RECON_ROWS) and 10-bit->8-bit
 * Bayer dither packing to RSX 'CELL' memory (H264_SPU_CMD_PACK_RSX).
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

#define H264_SPU_GROUP_PRIO 100
#define H264_REC_BUF_BYTES  (4u << 20)
#define H264_MAX_ROWS       128u

extern const uint8_t spu_h264_elf[];
extern const uint32_t spu_h264_elf_size;

struct ps3_h264_spu_pool {
  int                    num_spes;
  sysSpuImage            image;
  sys_spu_group_t        group;
  sys_spu_thread_t       threads[H264_SPU_MAX_SPES];
  sys_event_queue_t      event_q;
  int                    image_loaded;
  int                    event_q_created;
  int                    group_created;
  int                    thread_init[H264_SPU_MAX_SPES];
  int                    thread_conn[H264_SPU_MAX_SPES];
  int                    started;
  uint32_t               seq;

  h264_spu_job_t        *jobs;
  h264_spu_recon_hdr_t  *hdr_buf;
  h264_spu_row_entry_t  *row_tab;
  uint32_t              *row_prog;
  uint8_t               *rec_buf;
  uint32_t               rec_cap;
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

  pool->jobs     = memalign(128, (size_t)H264_SPU_MAX_SPES * sizeof(h264_spu_job_t));
  pool->hdr_buf  = memalign(128, sizeof(h264_spu_recon_hdr_t));
  pool->row_tab  = memalign(128, H264_MAX_ROWS * sizeof(h264_spu_row_entry_t));
  pool->row_prog = memalign(128, (H264_MAX_ROWS + 2u) * 128u);
  pool->rec_buf  = memalign(128, H264_REC_BUF_BYTES);
  pool->rec_cap  = H264_REC_BUF_BYTES;

  if (!pool->jobs || !pool->hdr_buf || !pool->row_tab || !pool->row_prog || !pool->rec_buf) {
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
  while (n_spes >= 1) {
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
      "h264_s0", "h264_s1", "h264_s2", "h264_s3", "h264_s4", "h264_s5"
    };
    sysSpuThreadAttribute thr_attr;
    sysSpuThreadArgument  thr_arg;
    memset(&thr_attr, 0, sizeof(thr_attr));
    memset(&thr_arg, 0, sizeof(thr_arg));
    thr_attr.name   = thr_names[i];
    thr_attr.nsize  = 8;
    thr_attr.option = SPU_THREAD_ATTR_DEC_SYNC_TB_ENABLE;

    if (sysSpuThreadInitialize(&pool->threads[i], pool->group, (u32)i,
                               &pool->image, &thr_attr, &thr_arg) != 0 ||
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

  TRACE(TRACE_INFO, "PS3_H264", "Initialized %d SPE workers (spu_h264.elf %u bytes, rec=%uKB)",
        pool->num_spes, spu_h264_elf_size, pool->rec_cap >> 10);
  return pool;
}

void ps3_h264_spu_destroy(ps3_h264_spu_pool_t *pool)
{
  if (pool == NULL)
    return;

  stop_group(pool);
  if (pool->event_q_created)
    sysEventQueueDestroy(pool->event_q, 0);
  if (pool->image_loaded)
    sysSpuImageClose(&pool->image);

  free(pool->rec_buf);
  free(pool->row_prog);
  free(pool->row_tab);
  free(pool->hdr_buf);
  free(pool->jobs);
  free(pool);
}

int ps3_h264_spu_active_count(const ps3_h264_spu_pool_t *pool)
{
  return (pool && pool->started) ? pool->num_spes : 0;
}

uint8_t *ps3_h264_spu_get_rec_buf(ps3_h264_spu_pool_t *pool, uint32_t *out_cap,
                                  h264_spu_row_entry_t **out_row_tab, uint32_t mb_h)
{
  if (pool == NULL || !pool->started || mb_h == 0 || mb_h > H264_MAX_ROWS)
    return NULL;
  if (out_cap)     *out_cap = pool->rec_cap;
  if (out_row_tab) *out_row_tab = pool->row_tab;
  return pool->rec_buf;
}

int ps3_h264_spu_recon_frame(ps3_h264_spu_pool_t *pool,
                             const ps3_h264_recon_desc_t *d)
{
  if (pool == NULL || !pool->started || d == NULL || d->mb_h == 0 || d->mb_h > H264_MAX_ROWS)
    return -1;

  uint32_t y0 = d->row_y0;
  uint32_t y1 = d->row_y1 ? d->row_y1 : d->mb_h;
  if (y0 >= y1 || y1 > d->mb_h)
    return -1;
  uint32_t band_h = y1 - y0;

  memcpy(pool->hdr_buf, d->hdr, sizeof(h264_spu_recon_hdr_t));
  if (d->row_tab != pool->row_tab)
    memcpy(pool->row_tab, d->row_tab, (size_t)d->mb_h * sizeof(h264_spu_row_entry_t));
  memset(pool->row_prog + (size_t)y0 * 32u, 0, (size_t)band_h * 128u);

  int n_spes = pool->num_spes;
  if ((uint32_t)n_spes > band_h)
    n_spes = (int)band_h;
  if (n_spes <= 0)
    n_spes = 1;

  uint32_t seq = ++pool->seq;
  for (int i = 0; i < n_spes; i++) {
    h264_spu_job_t *j = &pool->jobs[i];
    memset(j, 0, sizeof(*j));
    j->seq         = seq;
    j->cmd         = H264_SPU_CMD_RECON_ROWS;
    j->width       = d->width;
    j->height      = d->height;
    j->mb_w        = d->mb_w;
    j->mb_h        = d->mb_h;
    j->bit_depth   = d->bit_depth;
    j->row_start   = y0 + (uint32_t)i;
    j->row_end     = y1;
    j->row_step    = (uint32_t)n_spes;
    j->num_spes    = (uint32_t)n_spes;
    j->band_y0     = y0;
    j->hdr_ea      = ptr_to_ea(pool->hdr_buf);
    j->row_tab_ea  = ptr_to_ea(pool->row_tab);
    j->rec_ea      = ptr_to_ea(d->rec_buf);
    j->row_prog_ea = ptr_to_ea(pool->row_prog);
    for (int c = 0; c < 3; c++) {
      j->data_ea[c]  = d->data[c] ? ptr_to_ea(d->data[c]) : 0ULL;
      j->linesize[c] = d->linesize[c];
    }
  }

  __asm__ volatile("sync" ::: "memory");

  for (int i = 0; i < n_spes; i++) {
    uint64_t ea = ptr_to_ea(&pool->jobs[i]);
    sysSpuThreadWriteMb(pool->threads[i], (u32)(ea >> 32));
    sysSpuThreadWriteMb(pool->threads[i], (u32)(ea & 0xFFFFFFFFu));
  }

  int rc = 0;
  for (int i = 0; i < n_spes; i++) {
    sys_event_t ev;
    if (sysEventQueueReceive(pool->event_q, &ev, 5000000ULL) != 0) {
      TRACE(TRACE_ERROR, "PS3_H264", "SPU recon timeout (spe %d/%d)", i, n_spes);
      rc = -1;
      break;
    }
    if ((ev.data_2 & 0xFFu) != 0u)
      rc = -1;
  }

  __asm__ volatile("sync" ::: "memory");
  return rc;
}

void ps3_h264_spu_pack_rsx(ps3_h264_spu_pool_t *pool,
                           uint32_t width, uint32_t height,
                           uint8_t *const src_data[3], const int32_t src_linesize[3],
                           uint8_t *const dst_data[3], const int32_t dst_pitch[3])
{
  if (pool == NULL || !pool->started || height == 0)
    return;

  uint32_t pairs = height >> 1;
  int n_spes = pool->num_spes;
  if (pairs == 0)
    n_spes = 1;
  else if ((uint32_t)n_spes > pairs)
    n_spes = (int)pairs;

  uint32_t seq = ++pool->seq;
  for (int i = 0; i < n_spes; i++) {
    h264_spu_job_t *j = &pool->jobs[i];
    memset(j, 0, sizeof(*j));
    j->seq       = seq;
    j->cmd       = H264_SPU_CMD_PACK_RSX;
    j->width     = width;
    j->height    = height;
    j->bit_depth = 10;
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
    uint64_t ea = ptr_to_ea(&pool->jobs[i]);
    sysSpuThreadWriteMb(pool->threads[i], (u32)(ea >> 32));
    sysSpuThreadWriteMb(pool->threads[i], (u32)(ea & 0xFFFFFFFFu));
  }

  for (int i = 0; i < n_spes; i++) {
    sys_event_t ev;
    if (sysEventQueueReceive(pool->event_q, &ev, 5000000ULL) != 0)
      break;
  }

  __asm__ volatile("sync" ::: "memory");
}
