/*
 * PlayStation 3 VP9 Cell SPU Codec Driver (TEE VP9 0.4.12)
 *
 * Wraps the standalone non-RSX TEE VP9 building block (2 entropy + 4 pixel
 * SPEs, Profile 0 8-bit 4:2:0) for zero-copy RSX 'CELL' display inside Movian.
 * Allocates the 1 MB-aligned picture pool directly from LV2 memory outside
 * the TLSF heap and dynamically selects 720p/1080p/1440p/4K tiers when memory
 * permits.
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
#include <unistd.h>

#include <libavcodec/avcodec.h>
#include <libavutil/pixfmt.h>

#include <rsx/gcm_sys.h>
#include <sys/memory.h>
#include <sys/thread.h>
#include <ppu-lv2.h>

#include "main.h"
#include "arch/threads.h"
#include "media/media.h"
#include "video/video_decoder.h"
#include "misc/cancellable.h"

#include "tee_vp9/tee_vp9.h"

#define VP9_MB_ROUND_UP(x)   (((size_t)(x) + 0xFFFFFu) & ~(size_t)0xFFFFFu)
#define VP9_LV2_MIN_SPARE    (3u << 20)  /* headroom for 6 SPU groups outside TLSF */
#define VP9_HEAP_MIN_SPARE   (8u << 20)
#define VP9_REORDER_LAG_MAX  224u        /* stay under VIDEO_DECODER_REORDER_SIZE (256) */
#define VP9_BUILD_MARKER     "VP9-TEE-" TEE_VP9_VERSION " (" __DATE__ " " __TIME__ ")"

extern void glw_ps3_wait_rsx_quiet(void);

typedef struct vp9_pool {
  hts_mutex_t    lock;
  hts_cond_t     free_cond;
  int            refs;
  int            in_flight;
  int            max_held;
  int            closed;
  tvp9          *dec;
  sys_mem_addr_t sys_addr;
  uint8_t       *mem;
  size_t         mem_size;
  uint32_t       io_off;
} vp9_pool_t;

typedef struct vp9_pic_ref {
  vp9_pool_t   *pool;
  tvp9_picture  pic;
} vp9_pic_ref_t;

typedef struct ps3_vp9_dec {
  media_pipe_t *mp;
  vp9_pool_t   *pool;
  prop_t       *metainfo;
  int           last_w;
  int           last_h;
  int           stream_logged;
  int           fatal;
  int           seen_key;
  int           tier_w;
  int           tier_h;

  uint64_t      feed_seq;
  uint64_t      out_seq;
  uint32_t      delivered;
  uint32_t      dropped_err;
  uint32_t      win_frames;
  int64_t       win_start_us;
  uint64_t      win_dlv_us;
} ps3_vp9_dec_t;

typedef struct vp9_tier {
  int      max_w;
  int      max_h;
  int      pictures;
  int      tasks;
  uint32_t input_bytes;
  uint32_t entropy_pool;
  uint32_t records_pool;
  int      max_held;
} vp9_tier_t;

#define vp9_valid_duration(t) ((t) > 10000ULL && (t) < 1000000ULL)

static void vp9_log_cb(const char *line)
{
  TRACE(TRACE_INFO, "PS3_VP9", "%s", line);
}

static void vp9_get_mem_mb(uint32_t *sysfree_bytes, uint32_t *heap_free_bytes)
{
  struct {
    uint32_t total;
    uint32_t avail;
  } mi_sys = { 0, 0 };
  Lv2Syscall1(352, (uint64_t)(uintptr_t)&mi_sys);
  struct mallinfo mi = mallinfo();
  *sysfree_bytes  = mi_sys.avail;
  *heap_free_bytes = (uint32_t)(mi.fordblks > 0 ? mi.fordblks : 0);
}

static void vp9_pool_unref_locked(vp9_pool_t *p)
{
  p->refs--;
  if (p->refs > 0) {
    hts_mutex_unlock(&p->lock);
    return;
  }

  hts_mutex_unlock(&p->lock);
  if (p->mem != NULL) {
    glw_ps3_wait_rsx_quiet();
    __asm__ volatile("sync" ::: "memory");
    gcmUnmapEaIoAddress(p->mem);
    sysMemoryFree(p->sys_addr);
    p->mem = NULL;
  }
  hts_cond_destroy(&p->free_cond);
  hts_mutex_destroy(&p->lock);
  free(p);
}

static void vp9_pic_ref_release(void *aux)
{
  vp9_pic_ref_t *ref = (vp9_pic_ref_t *)aux;
  if (ref == NULL)
    return;
  vp9_pool_t *p = ref->pool;
  if (p != NULL) {
    hts_mutex_lock(&p->lock);
    if (!p->closed && p->dec != NULL)
      tvp9_release_picture(p->dec, &ref->pic);
    if (p->in_flight > 0)
      p->in_flight--;
    hts_cond_signal(&p->free_cond);
    vp9_pool_unref_locked(p);
  }
  free(ref);
}

static void vp9_update_metainfo(ps3_vp9_dec_t *hd, int w, int h)
{
  if (hd->metainfo == NULL || (hd->last_w == w && hd->last_h == h))
    return;
  hd->last_w = w;
  hd->last_h = h;
  char info[64];
  snprintf(info, sizeof(info), "VP9 %dx%d 8bit (SPU)", w, h);
  prop_set_string(hd->metainfo, info);
}

static void vp9_log_perf(ps3_vp9_dec_t *hd, int force)
{
  if (hd->pool == NULL || hd->pool->dec == NULL || hd->win_frames == 0)
    return;
  uint32_t target = (hd->last_w >= 2000) ? 30u : 60u;
  if (!force && hd->win_frames < target)
    return;

  int64_t now_us = arch_get_ts();
  int64_t elapsed_us = now_us - hd->win_start_us;
  if (elapsed_us <= 0)
    elapsed_us = 1;

  uint32_t fps_x10 = (uint32_t)(((uint64_t)hd->win_frames * 10000000ULL) / (uint64_t)elapsed_us);
  uint32_t dlv_ms  = (uint32_t)((hd->win_dlv_us / hd->win_frames) / 1000ULL);
  tvp9_stats st;
  tvp9_get_stats(hd->pool->dec, &st);

  uint32_t sfree = 0, hfree = 0;
  vp9_get_mem_mb(&sfree, &hfree);
  uint32_t ent_x10 = (uint32_t)(st.entropy_ms * 10.0 + 0.5);
  uint32_t pix_x10 = (uint32_t)(st.pixel_ms * 10.0 + 0.5);
  uint32_t dfps_x10 = (uint32_t)(st.fps * 10.0 + 0.5);

  TRACE(TRACE_INFO, "PS3_VP9",
        "[PERF] f=%u (+%u) %u.%u fps (dec %u.%u fps ent=%u.%ums pix=%u.%ums) dlv=%ums bwait=%d sys=%uMB heapfree=%uMB",
        hd->delivered, hd->win_frames,
        fps_x10 / 10u, fps_x10 % 10u,
        dfps_x10 / 10u, dfps_x10 % 10u,
        ent_x10 / 10u, ent_x10 % 10u,
        pix_x10 / 10u, pix_x10 % 10u,
        dlv_ms, st.buffer_waits,
        sfree >> 20, hfree >> 20);

  hd->win_start_us = now_us;
  hd->win_frames   = 0;
  hd->win_dlv_us   = 0;
}

static vp9_pool_t *vp9_try_open_tier(const vp9_tier_t *t, char *err, int errlen)
{
  tvp9_config c;
  tvp9_default(&c);
  c.entropy_spes = 2;
  c.pixel_spes   = 4;
  c.max_width    = t->max_w;
  c.max_height   = t->max_h;
  c.pictures     = t->pictures;
  c.tasks        = t->tasks;
  c.input_bytes  = t->input_bytes;
  c.entropy_pool = t->entropy_pool;
  c.records_pool = t->records_pool;
  c.rsx          = 0;
  c.log          = vp9_log_cb;

  size_t pic_sz = VP9_MB_ROUND_UP(tvp9_picture_memory_size(&c));
  size_t mem_sz = tvp9_memory_size(&c);

  uint32_t sfree = 0, hfree = 0;
  vp9_get_mem_mb(&sfree, &hfree);
  if ((size_t)sfree < pic_sz + VP9_LV2_MIN_SPARE ||
      (size_t)hfree < mem_sz + VP9_HEAP_MIN_SPARE) {
    TRACE(TRACE_INFO, "PS3_VP9",
          "Skipping tier %dx%d pic=%d task=%d (need LV2=%uMB heap=%uMB, avail LV2=%uMB heap=%uMB)",
          t->max_w, t->max_h, t->pictures, t->tasks,
          (unsigned)(pic_sz >> 20), (unsigned)(mem_sz >> 20),
          (unsigned)(sfree >> 20), (unsigned)(hfree >> 20));
    return NULL;
  }

  sys_mem_addr_t sys_addr = 0;
  if (sysMemoryAllocate(pic_sz, SYS_MEMORY_PAGE_SIZE_1M, &sys_addr) != 0) {
    TRACE(TRACE_INFO, "PS3_VP9", "sysMemoryAllocate(%uMB) failed for tier %dx%d",
          (unsigned)(pic_sz >> 20), t->max_w, t->max_h);
    return NULL;
  }

  uint8_t *mem = (uint8_t *)(intptr_t)sys_addr;
  u32 io_off = 0;
  if (gcmMapMainMemory(mem, (u32)pic_sz, &io_off) != 0) {
    TRACE(TRACE_INFO, "PS3_VP9", "gcmMapMainMemory(%uMB) failed for tier %dx%d",
          (unsigned)(pic_sz >> 20), t->max_w, t->max_h);
    sysMemoryFree(sys_addr);
    return NULL;
  }

  c.picture_memory       = mem;
  c.picture_memory_bytes = pic_sz;

  tvp9 *dec = tvp9_open(&c, err, errlen);
  if (dec == NULL) {
    TRACE(TRACE_INFO, "PS3_VP9", "tvp9_open(%dx%d pic=%d task=%d) failed: %s",
          t->max_w, t->max_h, t->pictures, t->tasks, err[0] ? err : "unknown");
    gcmUnmapEaIoAddress(mem);
    sysMemoryFree(sys_addr);
    return NULL;
  }

  vp9_pool_t *p = calloc(1, sizeof(*p));
  if (p == NULL) {
    tvp9_close(dec);
    gcmUnmapEaIoAddress(mem);
    sysMemoryFree(sys_addr);
    return NULL;
  }

  hts_mutex_init(&p->lock);
  hts_cond_init(&p->free_cond, &p->lock);
  p->refs     = 1;
  p->max_held = t->max_held;
  p->dec      = dec;
  p->sys_addr = sys_addr;
  p->mem      = mem;
  p->mem_size = pic_sz;
  p->io_off   = (uint32_t)io_off;

  vp9_get_mem_mb(&sfree, &hfree);
  TRACE(TRACE_INFO, "PS3_VP9",
        "[POOL] tier=%dx%d pic=%d task=%d max_held=%d lv2=%uMB heap=%uMB io=0x%08x free(sys=%uMB heap=%uMB)",
        t->max_w, t->max_h, t->pictures, t->tasks, t->max_held,
        (unsigned)(pic_sz >> 20), (unsigned)(mem_sz >> 20),
        (unsigned)io_off, sfree >> 20, hfree >> 20);
  return p;
}

static vp9_pool_t *vp9_open_for_size(int w, int h)
{
  char err[256];
  err[0] = '\0';

  if (w <= 0 || h <= 0) {
    w = 1920;
    h = 1080;
  }
  if (w > 4096 || h > 2304)
    return NULL;

  vp9_tier_t tiers[2];
  int n = 0;

  if (w <= 1280 && h <= 720) {
    tiers[n++] = (vp9_tier_t){ 1280, 720, 10, 4, 4u << 20, 8u << 20, 12u << 20, 3 };
    tiers[n++] = (vp9_tier_t){ 1280, 720,  8, 3, 3u << 20, 6u << 20, 10u << 20, 2 };
  } else if (w <= 1920 && h <= 1088) {
    tiers[n++] = (vp9_tier_t){ 1920, 1088, 10, 4, 6u << 20, 9u << 20, 14u << 20, 3 };
    tiers[n++] = (vp9_tier_t){ 1920, 1088,  8, 4, 4u << 20, 6u << 20, 10u << 20, 2 };
  } else if (w <= 2560 && h <= 1440) {
    tiers[n++] = (vp9_tier_t){ 2560, 1440, 10, 5, 6u << 20, 0,         0,         3 };
    tiers[n++] = (vp9_tier_t){ 2560, 1440,  8, 4, 4u << 20, 9u << 20, 14u << 20, 2 };
  } else {
    int mw = (w > 3840) ? w : 3840;
    int mh = (h > 2160) ? h : 2160;
    tiers[n++] = (vp9_tier_t){ mw, mh, 7, 4, 6u << 20, 0, 0, 2 };
    tiers[n++] = (vp9_tier_t){ mw, mh, 6, 3, 4u << 20, 0, 0, 2 };
  }

  for (int i = 0; i < n; i++) {
    vp9_pool_t *p = vp9_try_open_tier(&tiers[i], err, sizeof(err));
    if (p != NULL)
      return p;
  }
  return NULL;
}

static int vp9_wait_slot(ps3_vp9_dec_t *hd, int blocking)
{
  vp9_pool_t *p = hd->pool;
  hts_mutex_lock(&p->lock);
  while (p->in_flight >= p->max_held) {
    if (!blocking || (hd->mp != NULL && cancellable_is_cancelled(hd->mp->mp_cancellable))) {
      hts_mutex_unlock(&p->lock);
      return 0;
    }
    hts_cond_wait_timeout(&p->free_cond, &p->lock, 25);
  }
  hts_mutex_unlock(&p->lock);
  return 1;
}

static void vp9_deliver_picture(ps3_vp9_dec_t *hd, video_decoder_t *vd,
                                const media_codec_t *mc, const tvp9_picture *pic)
{
  uintptr_t idx = ((uintptr_t)pic->pts) & VIDEO_DECODER_REORDER_MASK;
  const media_buf_meta_t *mbm = &vd->vd_reorder[idx];
  if ((uint64_t)pic->pts > hd->out_seq)
    hd->out_seq = (uint64_t)pic->pts;

  if (mbm->mbm_skip || pic->width <= 0 || pic->height <= 0) {
    hts_mutex_lock(&hd->pool->lock);
    if (!hd->pool->closed && hd->pool->dec != NULL)
      tvp9_release_picture(hd->pool->dec, pic);
    hts_mutex_unlock(&hd->pool->lock);
    return;
  }

  const int w = pic->width;
  const int h = pic->height;

  frame_info_t fi;
  memset(&fi, 0, sizeof(fi));

  switch (mbm->mbm_aspect_override) {
    case 0:
    default:
      fi.fi_dar_num = w;
      fi.fi_dar_den = h;
      if (mc->sar_num > 0 && mc->sar_den > 0) {
        fi.fi_dar_num *= mc->sar_num;
        fi.fi_dar_den *= mc->sar_den;
      }
      break;
    case 1:
      fi.fi_dar_num = 4;
      fi.fi_dar_den = 3;
      break;
    case 2:
      fi.fi_dar_num = 16;
      fi.fi_dar_den = 9;
      break;
  }
  if (fi.fi_dar_num <= 0 || fi.fi_dar_den <= 0) {
    fi.fi_dar_num = w;
    fi.fi_dar_den = h;
  }

  int64_t pts = video_decoder_infer_pts(mbm, vd, 0);
  int duration = mbm->mbm_duration;
  if (!vp9_valid_duration(duration)) {
    if (vd->vd_prevpts != AV_NOPTS_VALUE && pts != AV_NOPTS_VALUE && pts > vd->vd_prevpts) {
      int64_t t = pts - vd->vd_prevpts;
      if (vp9_valid_duration(t))
        vd->vd_estimated_duration = t;
    }
    duration = vd->vd_estimated_duration;
  } else {
    vd->vd_estimated_duration = duration;
  }
  if (pts != AV_NOPTS_VALUE)
    vd->vd_prevpts = pts;
  if (duration < 10000)
    duration = 16667;

  vp9_pic_ref_t *ref = malloc(sizeof(*ref));
  if (ref == NULL) {
    hts_mutex_lock(&hd->pool->lock);
    if (!hd->pool->closed && hd->pool->dec != NULL)
      tvp9_release_picture(hd->pool->dec, pic);
    hts_mutex_unlock(&hd->pool->lock);
    return;
  }
  ref->pool = hd->pool;
  ref->pic  = *pic;

  hts_mutex_lock(&hd->pool->lock);
  hd->pool->refs++;
  hd->pool->in_flight++;
  hts_mutex_unlock(&hd->pool->lock);

  fi.fi_type        = 'CELL';
  fi.fi_pix_fmt     = AV_PIX_FMT_YUV420P;
  fi.fi_width       = w;
  fi.fi_height      = h;
  fi.fi_pts         = pts;
  fi.fi_epoch       = mbm->mbm_epoch;
  fi.fi_user_time   = mbm->mbm_user_time;
  fi.fi_duration    = duration;
  fi.fi_drive_clock = mbm->mbm_drive_clock;
  fi.fi_color_space = COLOR_SPACE_UNSET;
  fi.fi_u32[0]      = hd->pool->io_off + pic->offset_y;
  fi.fi_u32[1]      = hd->pool->io_off + pic->offset_u;
  fi.fi_u32[2]      = hd->pool->io_off + pic->offset_v;
  fi.fi_pitch[0]    = pic->stride_y;
  fi.fi_pitch[1]    = pic->stride_c;
  fi.fi_pitch[2]    = pic->stride_c;
  fi.fi_ref_release = vp9_pic_ref_release;
  fi.fi_ref_aux     = ref;

  vp9_update_metainfo(hd, w, h);
  if (!hd->stream_logged) {
    hd->stream_logged = 1;
    TRACE(TRACE_INFO, "PS3_VP9",
          "[STREAM] %dx%d stride=%d/%d off=0x%x/0x%x/0x%x io_base=0x%08x engine=CELL",
          w, h, pic->stride_y, pic->stride_c,
          (unsigned)pic->offset_y, (unsigned)pic->offset_u, (unsigned)pic->offset_v,
          (unsigned)hd->pool->io_off);
  }

  int64_t t0 = arch_get_ts();
  if (video_deliver_frame(vd, &fi) != 0)
    vp9_pic_ref_release(ref);
  hd->win_dlv_us += (uint64_t)(arch_get_ts() - t0);
  hd->delivered++;
  hd->win_frames++;
  vp9_log_perf(hd, 0);
}

static int vp9_drain(ps3_vp9_dec_t *hd, video_decoder_t *vd,
                     const media_codec_t *mc, int wait_all)
{
  tvp9_picture pic;
  for (;;) {
    if (hd->mp != NULL && cancellable_is_cancelled(hd->mp->mp_cancellable))
      return -1;

    if (!vp9_wait_slot(hd, wait_all))
      return 0;

    int r = tvp9_get_picture(hd->pool->dec, &pic);
    if (r == 1) {
      vp9_deliver_picture(hd, vd, mc, &pic);
      continue;
    }
    if (r == -1) {
      const char *e = tvp9_error(hd->pool->dec);
      if (e != NULL) {
        TRACE(TRACE_ERROR, "PS3_VP9", "Decoder stopped: %s", e);
        hd->fatal = 1;
      }
      return -1;
    }
    if (!wait_all)
      return 0;
    usleep(1000);
  }
}

static void ps3_vp9_flush(media_codec_t *mc, video_decoder_t *vd)
{
  (void)vd;
  ps3_vp9_dec_t *hd = (ps3_vp9_dec_t *)mc->opaque;
  if (hd == NULL || hd->pool == NULL || hd->pool->dec == NULL)
    return;

  /* Wait briefly for GLW to drop any currently held surfaces before flush */
  hts_mutex_lock(&hd->pool->lock);
  for (int i = 0; i < 20 && hd->pool->in_flight > 0; i++)
    hts_cond_wait_timeout(&hd->pool->free_cond, &hd->pool->lock, 25);
  hts_mutex_unlock(&hd->pool->lock);

  if (tvp9_flush(hd->pool->dec) != 0) {
    const char *e = tvp9_error(hd->pool->dec);
    TRACE(TRACE_ERROR, "PS3_VP9", "tvp9_flush failed: %s", e ? e : "unknown");
    hd->fatal = 1;
  } else {
    hd->fatal = 0;
    hd->seen_key = 0;
    hd->feed_seq = 0;
    hd->out_seq  = 0;
  }
}

static void ps3_vp9_close(media_codec_t *mc)
{
  ps3_vp9_dec_t *hd = (ps3_vp9_dec_t *)mc->opaque;
  if (hd == NULL)
    return;

  vp9_log_perf(hd, 1);

  if (hd->pool != NULL) {
    vp9_pool_t *p = hd->pool;
    hts_mutex_lock(&p->lock);
    p->closed = 1;
    tvp9 *dec = p->dec;
    p->dec = NULL;
    hts_mutex_unlock(&p->lock);

    /* Immediately stop all 6 SPEs so another codec can acquire them */
    if (dec != NULL)
      tvp9_close(dec);

    hts_mutex_lock(&p->lock);
    vp9_pool_unref_locked(p);
    hd->pool = NULL;
  }

  prop_ref_dec(hd->metainfo);
  free(hd);
  mc->opaque = NULL;
}

static void ps3_vp9_decode(media_codec_t *mc, video_decoder_t *vd,
                           media_queue_t *mq, media_buf_t *mb, int reqsize)
{
  (void)reqsize;
  ps3_vp9_dec_t *hd = (ps3_vp9_dec_t *)mc->opaque;
  if (hd == NULL || hd->pool == NULL || hd->pool->dec == NULL)
    return;

  if (hd->metainfo == NULL && mq != NULL)
    hd->metainfo = prop_ref_inc(mq->mq_prop_codec);

  if (mb->mb_data == NULL || mb->mb_size == 0) {
    if (!hd->fatal) {
      tvp9_end_of_stream(hd->pool->dec);
      vp9_drain(hd, vd, mc, 1);
    }
    return;
  }

  if (hd->fatal)
    return;

  if (!hd->seen_key) {
    int pw = 0, ph = 0, prof = -1;
    int pr = tvp9_probe(mb->mb_data, mb->mb_size, &pw, &ph, &prof);
    if (pr == 1) {
      if (prof != 0) {
        TRACE(TRACE_ERROR, "PS3_VP9", "Unsupported VP9 profile %d", prof);
        hd->fatal = 1;
        return;
      }
      hd->seen_key = 1;
    } else {
      return;
    }
  }

  /* Prevent vd_reorder[256] wraparound if input queue contains tiny packets */
  while ((hd->feed_seq - hd->out_seq) >= VP9_REORDER_LAG_MAX) {
    if (hd->mp != NULL && cancellable_is_cancelled(hd->mp->mp_cancellable))
      return;
    if (vp9_drain(hd, vd, mc, 0) < 0)
      return;
    usleep(1000);
  }

  uint64_t seq = ++hd->feed_seq;
  uintptr_t idx = (uintptr_t)seq & VIDEO_DECODER_REORDER_MASK;
  copy_mbm_from_mb(&vd->vd_reorder[idx], mb);

  for (;;) {
    vp9_drain(hd, vd, mc, 0);
    if (hd->fatal || (hd->mp != NULL && cancellable_is_cancelled(hd->mp->mp_cancellable)))
      return;

    int r = tvp9_feed(hd->pool->dec, mb->mb_data, mb->mb_size, (int64_t)seq);
    if (r == 1)
      break;
    if (r == -1) {
      if (hd->dropped_err < 8u) {
        const char *e = tvp9_error(hd->pool->dec);
        TRACE(TRACE_INFO, "PS3_VP9", "tvp9_feed refused packet (%u bytes): %s",
              (unsigned)mb->mb_size, e ? e : "oversized/invalid");
        hd->dropped_err++;
      }
      if (tvp9_error(hd->pool->dec) != NULL)
        hd->fatal = 1;
      break;
    }
    usleep(1000);
  }

  vp9_drain(hd, vd, mc, 0);
  sysThreadYield();
}

static int ps3_vp9_codec_create(media_codec_t *mc, const media_codec_params_t *mcp,
                                media_pipe_t *mp)
{
  if (mc->codec_id != AV_CODEC_ID_VP9 || mp == NULL || mcp == NULL)
    return 1;

  if (mcp->profile >= 0 && mcp->profile != AV_PROFILE_VP9_0) {
    TRACE(TRACE_INFO, "PS3_VP9", "Declining VP9 profile %d (Profile 0 only)", mcp->profile);
    return 1;
  }

  if (mcp->width > 4096 || mcp->height > 2304) {
    TRACE(TRACE_INFO, "PS3_VP9", "Declining VP9 %ux%u (>4096x2304)", mcp->width, mcp->height);
    return 1;
  }

  vp9_pool_t *pool = vp9_open_for_size((int)mcp->width, (int)mcp->height);
  if (pool == NULL) {
    TRACE(TRACE_INFO, "PS3_VP9", "Could not open TEE VP9 for %ux%u; falling back to libav",
          mcp->width, mcp->height);
    return 1;
  }

  ps3_vp9_dec_t *hd = calloc(1, sizeof(*hd));
  if (hd == NULL) {
    hts_mutex_lock(&pool->lock);
    pool->closed = 1;
    tvp9 *dec = pool->dec;
    pool->dec = NULL;
    hts_mutex_unlock(&pool->lock);
    tvp9_close(dec);
    hts_mutex_lock(&pool->lock);
    vp9_pool_unref_locked(pool);
    return 1;
  }

  hd->mp           = mp;
  hd->pool         = pool;
  hd->tier_w       = (int)mcp->width;
  hd->tier_h       = (int)mcp->height;
  hd->win_start_us = arch_get_ts();

  mc->opaque         = hd;
  mc->decode         = ps3_vp9_decode;
  mc->flush          = ps3_vp9_flush;
  mc->close          = ps3_vp9_close;
  mc->mc_accelerated = 1;

  uint32_t sfree = 0, hfree = 0;
  vp9_get_mem_mb(&sfree, &hfree);
  TRACE(TRACE_INFO, "PS3_VP9",
        "Opened [%s] profile=%d %ux%u sys=%uMB heapfree=%uMB",
        VP9_BUILD_MARKER, mcp->profile, mcp->width, mcp->height,
        sfree >> 20, hfree >> 20);
  return 0;
}

/* Registered at priority 115 (before generic libav @ 1000) */
REGISTER_CODEC(NULL, ps3_vp9_codec_create, 115);
