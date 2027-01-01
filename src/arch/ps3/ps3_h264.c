/*
 * PlayStation 3 H.264 High 10 Codec Driver (Phase 1)
 *
 * Claims H.264 High 10 streams declined by Sony cellVdec (ps3_vdec.c),
 * decodes via FFmpeg 9.0 with accurate 10-bit DPB handling, and offloads
 * 10-bit BE -> 8-bit 2x2 Bayer ordered dither packing to Cell SPEs
 * (reusing ps3_hevc_spu_pack_rsx) into a 1 MB-aligned gcmMapMainMemory
 * ('CELL') texture pool for zero-copy RSX display.
 *
 * Logs per-window decode/pack/delivery timings and LV2/TLSF memory headroom
 * to guide Phase 2 (10-bit AltiVec) and Phase 3 (SPU pixel/deblock) work.
 *
 * Copyright (C) 2026 HEVC-PS3 Project
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <malloc.h>

#include <libavcodec/avcodec.h>
#include <libswscale/swscale.h>
#include <libavutil/frame.h>
#include <libavutil/mem.h>
#include <libavutil/pixfmt.h>

#include <rsx/gcm_sys.h>
#include <rsx/rsx.h>
#include <sys/memory.h>
#include <sys/thread.h>
#include <ppu-lv2.h>

#include "main.h"
#include "arch/threads.h"
#include "media/media.h"
#include "video/video_decoder.h"
#include "misc/cancellable.h"

#include "ps3_h264_spu.h"

extern void ff_ps3_h264_attach_full(AVCodecContext *avctx, void *full_cb, void *opaque);

#define H264_CELL_POOL_MAX_SLOTS 8
#define H264_MB_ROUND_UP(x)      (((size_t)(x) + 0xFFFFFu) & ~(size_t)0xFFFFFu)
#define H264_PITCH_ALIGN(x)      (((x) + 63) & ~63)
#define H264_HI10_BUILD_MARKER   "H264-FullSPU-SIMD-p6 (" __DATE__ " " __TIME__ ")"

extern volatile uint32_t glw_ps3_frame_hb;
extern volatile uint32_t glw_ps3_phase;
extern volatile int64_t  glw_ps3_last_frame_us;
extern void glw_ps3_wait_rsx_quiet(void);

typedef struct {
  uint64_t slice_tb;
  uint64_t cabac_tb;
  uint64_t recon_tb;
  uint64_t deblock_tb;
  uint64_t mc_tb;
  uint64_t intra_tb;
  uint64_t idct_tb;
  uint32_t mbs;
  uint32_t intra_mbs;
  uint32_t enabled;
} ff_h264_ppc_prof_t;
extern ff_h264_ppc_prof_t ff_h264_ppc_prof;

static inline uint64_t h264_read_tb(void)
{
  uint64_t ret;
  __asm__ volatile ("mftb %0" : "=r"(ret));
  return ret;
}

static inline void h264_prof_reset(uint32_t enable)
{
  memset(&ff_h264_ppc_prof, 0, sizeof(ff_h264_ppc_prof));
  ff_h264_ppc_prof.enabled = enable;
}

typedef struct h264_cell_pool h264_cell_pool_t;

typedef struct h264_cell_slot {
  h264_cell_pool_t *pool;
  uint8_t          *ptr[3];
  uint32_t          io_off[3];
  int32_t           pitch[3];
  int               busy;
} h264_cell_slot_t;

struct h264_cell_pool {
  hts_mutex_t      lock;
  hts_cond_t       free_cond;
  int              refs;
  int              width;
  int              height;
  int              num_slots;
  sys_mem_addr_t   sys_addr;
  uint8_t         *mem;
  size_t           mem_size;
  uint32_t         base_io_off;
  h264_cell_slot_t slots[H264_CELL_POOL_MAX_SLOTS];
  int              next_rr;
};

typedef struct ps3_h264_dec {
  media_pipe_t        *mp;
  ps3_h264_spu_pool_t *spu;
  h264_cell_pool_t    *cell_pool;
  int                  cell_pool_failed;
  AVFrame             *frame;
  prop_t              *metainfo;
  int                  last_w;
  int                  last_h;
  int                  last_depth;
  int                  last_cell;
  int                  stream_logged;
  int                  profile;
  int                  level;

  int64_t              win_start_us;
  uint64_t             win_start_tb;
  uint64_t             win_dec_us;
  uint64_t             win_dec_max_us;
  uint64_t             win_pack_us;
  uint64_t             win_spu_rec_us;
  uint64_t             win_cabac_ticks;
  uint64_t             win_pix_ticks;
  uint32_t             win_rec_kb_sum;
  uint32_t             win_rec_kb_max;
  uint32_t             win_spu_frames;
  uint64_t             win_dlv_us;
  uint32_t             total_frames;
  uint32_t             win_frames;
  uint32_t             stat_cell_frames;
  uint32_t             stat_lavc_frames;
  uint32_t             stat_cell_waits;
  uint32_t             stat_cell_timeouts;
} ps3_h264_dec_t;

#define h264_valid_duration(t) ((t) > 10000ULL && (t) < 1000000ULL)

static void h264_get_mem_mb(uint32_t *sysfree_mb, uint32_t *heap_used_mb)
{
  struct {
    uint32_t total;
    uint32_t avail;
  } mi_sys = { 0, 0 };
  Lv2Syscall1(352, (uint64_t)(uintptr_t)&mi_sys);
  struct mallinfo mi = mallinfo();
  *sysfree_mb   = mi_sys.avail >> 20;
  *heap_used_mb = (uint32_t)mi.uordblks >> 20;
}

static void h264_cell_pool_unref_locked(h264_cell_pool_t *p)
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
  }
  hts_cond_destroy(&p->free_cond);
  hts_mutex_destroy(&p->lock);
  free(p);
}

static void h264_cell_slot_release(void *aux)
{
  h264_cell_slot_t *s = (h264_cell_slot_t *)aux;
  if (s == NULL || s->pool == NULL)
    return;

  h264_cell_pool_t *p = s->pool;
  hts_mutex_lock(&p->lock);
  s->busy = 0;
  hts_cond_signal(&p->free_cond);
  h264_cell_pool_unref_locked(p);
}

static h264_cell_pool_t *h264_cell_pool_create(int w, int h)
{
  int cw = (w + 1) >> 1;
  int ch = (h + 1) >> 1;
  int32_t py = H264_PITCH_ALIGN(w);
  int32_t pc = H264_PITCH_ALIGN(cw);

  size_t y_bytes = (size_t)py * (size_t)h;
  size_t c_bytes = (size_t)pc * (size_t)ch;
  size_t slot_sz = ((y_bytes + 2u * c_bytes) + 127u) & ~(size_t)127u;

  /*
   * Keep the RSX main-memory pool compact (6->4->3 slots at >=1280px) so
   * High 10@L5 DPBs with up to 12-16 10-bit reference frames have headroom
   * in LV2 memory outside the TLSF heap.
   */
  int nslots = (w >= 1280) ? 6 : H264_CELL_POOL_MAX_SLOTS;
  sys_mem_addr_t sys_addr = 0;
  size_t tot_sz = 0;
  struct {
    uint32_t total;
    uint32_t avail;
  } mi_sys = { 0, 0 };
  Lv2Syscall1(352, (uint64_t)(uintptr_t)&mi_sys);

  while (nslots >= 3) {
    tot_sz = H264_MB_ROUND_UP(slot_sz * (size_t)nslots);
    if (nslots > 4 && mi_sys.avail < (uint32_t)(tot_sz + (12u << 20))) {
      nslots -= 2;
      continue;
    }
    if (nslots == 4 && mi_sys.avail < (uint32_t)(tot_sz + (8u << 20))) {
      nslots = 3;
      continue;
    }
    if (sysMemoryAllocate(tot_sz, SYS_MEMORY_PAGE_SIZE_1M, &sys_addr) == 0)
      break;
    sys_addr = 0;
    nslots = (nslots > 4) ? (nslots - 2) : (nslots - 1);
  }
  if (sys_addr == 0) {
    uint32_t sfree = 0, hused = 0;
    h264_get_mem_mb(&sfree, &hused);
    TRACE(TRACE_INFO, "PS3_H264",
          "sysMemoryAllocate(%dx%d) unavailable (sysfree=%uMB heap=%uMB); using LAVC fallback",
          w, h, sfree, hused);
    return NULL;
  }

  uint8_t *mem = (uint8_t *)(intptr_t)sys_addr;
  u32 io_off = 0;
  if (gcmMapMainMemory(mem, (u32)tot_sz, &io_off) != 0) {
    TRACE(TRACE_INFO, "PS3_H264", "gcmMapMainMemory(%u bytes) unavailable; using LAVC fallback",
          (unsigned)tot_sz);
    sysMemoryFree(sys_addr);
    return NULL;
  }

  h264_cell_pool_t *p = calloc(1, sizeof(*p));
  if (p == NULL) {
    gcmUnmapEaIoAddress(mem);
    sysMemoryFree(sys_addr);
    return NULL;
  }

  hts_mutex_init(&p->lock);
  hts_cond_init(&p->free_cond, &p->lock);
  p->refs        = 1;
  p->width       = w;
  p->height      = h;
  p->num_slots   = nslots;
  p->sys_addr    = sys_addr;
  p->mem         = mem;
  p->mem_size    = tot_sz;
  p->base_io_off = io_off;

  for (int i = 0; i < nslots; i++) {
    size_t off0 = (size_t)i * slot_sz;
    size_t off1 = off0 + y_bytes;
    size_t off2 = off1 + c_bytes;

    h264_cell_slot_t *s = &p->slots[i];
    s->pool      = p;
    s->ptr[0]    = mem + off0;
    s->ptr[1]    = mem + off1;
    s->ptr[2]    = mem + off2;
    s->io_off[0] = (uint32_t)(io_off + off0);
    s->io_off[1] = (uint32_t)(io_off + off1);
    s->io_off[2] = (uint32_t)(io_off + off2);
    s->pitch[0]  = py;
    s->pitch[1]  = pc;
    s->pitch[2]  = pc;
    s->busy      = 0;
  }

  uint32_t sfree = 0, hused = 0;
  h264_get_mem_mb(&sfree, &hused);
  TRACE(TRACE_INFO, "PS3_H264",
        "[CELL_POOL] %dx%d slots=%d mem=%uKB base_io=0x%08x pitch=%d/%d sysfree=%uMB heap=%uMB",
        w, h, nslots, (unsigned)(tot_sz >> 10),
        (unsigned)io_off, (int)py, (int)pc, sfree, hused);
  return p;
}

static h264_cell_slot_t *h264_cell_pool_acquire(ps3_h264_dec_t *hd, h264_cell_pool_t *p,
                                                int *out_refs, uint32_t *out_busy_mask)
{
  if (p == NULL)
    return NULL;
  if (hd->mp != NULL && cancellable_is_cancelled(hd->mp->mp_cancellable))
    return NULL;

  const int nslots = p->num_slots;
  hts_mutex_lock(&p->lock);
  for (int attempt = 0; attempt < 12; attempt++) {
    for (int i = 0; i < nslots; i++) {
      int idx = (p->next_rr + i) % nslots;
      if (!p->slots[idx].busy) {
        p->slots[idx].busy = 1;
        p->next_rr = (idx + 1) % nslots;
        p->refs++;
        hts_mutex_unlock(&p->lock);
        return &p->slots[idx];
      }
    }
    if (hd->mp != NULL && cancellable_is_cancelled(hd->mp->mp_cancellable)) {
      hts_mutex_unlock(&p->lock);
      return NULL;
    }
    hd->stat_cell_waits++;
    hts_cond_wait_timeout(&p->free_cond, &p->lock, 25);
  }
  uint32_t bmask = 0;
  for (int i = 0; i < nslots; i++) {
    if (p->slots[i].busy)
      bmask |= (1u << i);
  }
  if (out_refs != NULL)
    *out_refs = p->refs;
  if (out_busy_mask != NULL)
    *out_busy_mask = bmask;
  hd->stat_cell_timeouts++;
  hts_mutex_unlock(&p->lock);
  return NULL;
}

static int h264_colorspace_from_av(enum AVColorSpace cs)
{
  switch (cs) {
    case AVCOL_SPC_BT709:      return COLOR_SPACE_BT_709;
    case AVCOL_SPC_BT470BG:
    case AVCOL_SPC_SMPTE170M:  return COLOR_SPACE_BT_601;
    case AVCOL_SPC_SMPTE240M:  return COLOR_SPACE_SMPTE_240M;
    case AVCOL_SPC_BT2020_NCL:
    case AVCOL_SPC_BT2020_CL:  return COLOR_SPACE_BT_2020;
    default:                   return COLOR_SPACE_UNSET;
  }
}

static int h264_pixfmt_bit_depth(enum AVPixelFormat fmt)
{
  switch (fmt) {
    case AV_PIX_FMT_YUV420P10BE:
    case AV_PIX_FMT_YUV420P10LE:
      return 10;
    case AV_PIX_FMT_YUV420P12BE:
    case AV_PIX_FMT_YUV420P12LE:
      return 12;
    default:
      return 8;
  }
}

static void h264_update_metainfo(ps3_h264_dec_t *hd, int w, int h, int bit_depth, int using_cell)
{
  if (hd->metainfo == NULL)
    return;
  if (hd->last_w == w && hd->last_h == h &&
      hd->last_depth == bit_depth && hd->last_cell == using_cell)
    return;

  hd->last_w     = w;
  hd->last_h     = h;
  hd->last_depth = bit_depth;
  hd->last_cell  = using_cell;

  char info[64];
  snprintf(info, sizeof(info), "H.264 %dx%d %dbit (%s)",
           w, h, bit_depth,
           using_cell ? "SPU" : "LAVC");
  prop_set_string(hd->metainfo, info);
}

static void h264_log_perf(ps3_h264_dec_t *hd, int force)
{
  if (hd->win_frames == 0)
    return;
  uint32_t win_target = (hd->last_w >= 1280) ? 20u : 60u;
  if (!force && hd->win_frames < win_target)
    return;

  int64_t now_us = arch_get_ts();
  uint64_t now_tb = h264_read_tb();
  int64_t elapsed_us = now_us - hd->win_start_us;
  if (elapsed_us <= 0)
    elapsed_us = 1;
  uint64_t wall_tb = now_tb - hd->win_start_tb;
  uint64_t tb_per_ms = (elapsed_us >= 1000 && wall_tb > 0) ? ((wall_tb * 1000ULL) / (uint64_t)elapsed_us) : 79800ULL;
  if (tb_per_ms < 50000ULL || tb_per_ms > 120000ULL)
    tb_per_ms = 79800ULL;
  uint64_t tb_per_x10 = tb_per_ms / 10ULL;

  uint32_t n = hd->win_frames;
  uint32_t fps_x10 = (uint32_t)(((uint64_t)n * 10000000ULL) / (uint64_t)elapsed_us);
  uint32_t dec_avg_ms = (uint32_t)((hd->win_dec_us / n) / 1000ULL);
  uint32_t dec_max_ms = (uint32_t)(hd->win_dec_max_us / 1000ULL);
  uint32_t pack_ms = (uint32_t)((hd->win_pack_us / n) / 1000ULL);
  uint32_t spu_ms  = hd->win_spu_frames ? (uint32_t)((hd->win_spu_rec_us / hd->win_spu_frames) / 1000ULL) : 0u;
  uint32_t c_ms    = hd->win_spu_frames ? (uint32_t)((hd->win_cabac_ticks / hd->win_spu_frames) / tb_per_ms) : 0u;
  uint32_t p_ms    = hd->win_spu_frames ? (uint32_t)((hd->win_pix_ticks / hd->win_spu_frames) / tb_per_ms) : 0u;
  uint32_t rec_kb  = hd->win_spu_frames ? (hd->win_rec_kb_sum / hd->win_spu_frames) : 0u;
  uint32_t dlv_ms = (uint32_t)((hd->win_dlv_us / n) / 1000ULL);
  uint32_t slice_x10 = (uint32_t)((ff_h264_ppc_prof.slice_tb / n) / tb_per_x10);
  uint32_t cabac_x10 = (uint32_t)((ff_h264_ppc_prof.cabac_tb / n) / tb_per_x10);
  uint32_t recon_x10 = (uint32_t)((ff_h264_ppc_prof.recon_tb / n) / tb_per_x10);
  uint32_t dbk_x10   = (uint32_t)((ff_h264_ppc_prof.deblock_tb / n) / tb_per_x10);
  int32_t  other_x10 = (int32_t)slice_x10 - (int32_t)(cabac_x10 + recon_x10 + dbk_x10);
  if (other_x10 < 0) other_x10 = 0;
  uint32_t mbs_avg   = ff_h264_ppc_prof.mbs / n;
  uint32_t imbs_avg  = ff_h264_ppc_prof.intra_mbs / n;
  uint32_t sfree = 0, hused = 0;
  h264_get_mem_mb(&sfree, &hused);

  TRACE(TRACE_INFO, "PS3_H264",
        "[PERF] f=%u (+%u) %u.%u fps dec=%ums(max %ums) pack=%ums dlv=%ums cell=%u lavc=%u wait=%u to=%u sys=%uMB heap=%uMB",
        hd->total_frames, n,
        fps_x10 / 10u, fps_x10 % 10u,
        dec_avg_ms, dec_max_ms, pack_ms, dlv_ms,
        hd->stat_cell_frames, hd->stat_lavc_frames,
        hd->stat_cell_waits, hd->stat_cell_timeouts,
        sfree, hused);
  TRACE(TRACE_INFO, "PS3_H264",
        "[STAGE] slice=%u.%u spu_wall=%ums (cabac=%ums pix=%ums) rec=%uKB(max %uKB) ppu_c=%u.%u emit=%u.%u dbk=%u.%u mbs=%u",
        slice_x10 / 10u, slice_x10 % 10u,
        spu_ms, c_ms, p_ms, rec_kb, hd->win_rec_kb_max,
        cabac_x10 / 10u, cabac_x10 % 10u,
        recon_x10 / 10u, recon_x10 % 10u,
        dbk_x10 / 10u, dbk_x10 % 10u,
        mbs_avg);
  (void)other_x10;
  (void)imbs_avg;

  hd->win_start_us    = now_us;
  hd->win_start_tb    = now_tb;
  hd->win_dec_us      = 0;
  hd->win_dec_max_us  = 0;
  hd->win_pack_us     = 0;
  hd->win_spu_rec_us  = 0;
  hd->win_cabac_ticks = 0;
  hd->win_pix_ticks   = 0;
  hd->win_rec_kb_sum  = 0;
  hd->win_rec_kb_max = 0;
  hd->win_spu_frames = 0;
  hd->win_dlv_us     = 0;
  hd->win_frames     = 0;
  h264_prof_reset(1);
}

static void h264_deliver_frame(ps3_h264_dec_t *hd, video_decoder_t *vd,
                               AVCodecContext *ctx, AVFrame *frame,
                               const media_codec_t *mc)
{
  uintptr_t reorder_idx = ((uintptr_t)frame->opaque) & VIDEO_DECODER_REORDER_MASK;
  const media_buf_meta_t *mbm = &vd->vd_reorder[reorder_idx];

  if (mbm->mbm_skip || frame->width <= 0 || frame->height <= 0)
    return;

  const int w = frame->width;
  const int h = frame->height;
  const int bit_depth = h264_pixfmt_bit_depth(frame->format);

  frame_info_t fi;
  memset(&fi, 0, sizeof(fi));

  switch (mbm->mbm_aspect_override) {
    case 0:
    default:
      fi.fi_dar_num = w;
      fi.fi_dar_den = h;
      if (frame->sample_aspect_ratio.num > 0 && frame->sample_aspect_ratio.den > 0) {
        fi.fi_dar_num *= frame->sample_aspect_ratio.num;
        fi.fi_dar_den *= frame->sample_aspect_ratio.den;
      } else if (ctx->sample_aspect_ratio.num > 0 && ctx->sample_aspect_ratio.den > 0) {
        fi.fi_dar_num *= ctx->sample_aspect_ratio.num;
        fi.fi_dar_den *= ctx->sample_aspect_ratio.den;
      } else if (mc->sar_num > 0 && mc->sar_den > 0) {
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

  int64_t pts = video_decoder_infer_pts(mbm, vd, frame->pict_type == AV_PICTURE_TYPE_B);
  int duration = mbm->mbm_duration;
  if (!h264_valid_duration(duration)) {
    if (vd->vd_prevpts != AV_NOPTS_VALUE && pts != AV_NOPTS_VALUE && pts > vd->vd_prevpts) {
      int64_t t = pts - vd->vd_prevpts;
      if (h264_valid_duration(t))
        vd->vd_estimated_duration = t;
    }
    duration = vd->vd_estimated_duration;
  } else {
    vd->vd_estimated_duration = duration;
  }
  if (pts != AV_NOPTS_VALUE)
    vd->vd_prevpts = pts;

  if (duration == 0 && ctx->framerate.num > 0 && ctx->framerate.den > 0)
    duration = (int)(1000000LL * ctx->framerate.den / ctx->framerate.num);
  if (duration < 10000)
    duration = 40000;

  fi.fi_width       = w;
  fi.fi_height      = h;
  fi.fi_pts         = pts;
  fi.fi_epoch       = mbm->mbm_epoch;
  fi.fi_user_time   = mbm->mbm_user_time;
  fi.fi_duration    = duration;
  fi.fi_drive_clock = mbm->mbm_drive_clock;
  fi.fi_interlaced  = 0;
  fi.fi_tff         = 0;
  fi.fi_prescaled   = 0;
  fi.fi_color_space = h264_colorspace_from_av(ctx->colorspace);

  if (!hd->cell_pool_failed &&
      (hd->cell_pool == NULL || hd->cell_pool->width != w || hd->cell_pool->height != h)) {
    if (hd->cell_pool != NULL) {
      hts_mutex_lock(&hd->cell_pool->lock);
      h264_cell_pool_unref_locked(hd->cell_pool);
      hd->cell_pool = NULL;
    }
    hd->cell_pool = h264_cell_pool_create(w, h);
    if (hd->cell_pool == NULL)
      hd->cell_pool_failed = 1;
  }

  if (hd->mp != NULL && cancellable_is_cancelled(hd->mp->mp_cancellable))
    return;

  const int64_t dlv_t0 = arch_get_ts();
  h264_cell_slot_t *slot = NULL;
  int pool_refs = 0;
  uint32_t busy_mask = 0;
  if (hd->cell_pool != NULL && hd->spu != NULL &&
      (frame->format == AV_PIX_FMT_YUV420P10BE ||
       frame->format == AV_PIX_FMT_YUV420P)) {
    slot = h264_cell_pool_acquire(hd, hd->cell_pool, &pool_refs, &busy_mask);
  }

  if (slot != NULL) {
    uint8_t *const src_data[3]    = { frame->data[0], frame->data[1], frame->data[2] };
    const int32_t src_linesize[3] = { frame->linesize[0], frame->linesize[1], frame->linesize[2] };

    const int64_t pck_t0 = arch_get_ts();
    ps3_h264_spu_pack_rsx(hd->spu, (uint32_t)w, (uint32_t)h, (uint32_t)bit_depth,
                          src_data, src_linesize,
                          slot->ptr, slot->pitch);
    hd->win_pack_us += (uint64_t)(arch_get_ts() - pck_t0);

    fi.fi_type        = 'CELL';
    fi.fi_pix_fmt     = AV_PIX_FMT_YUV420P;
    fi.fi_u32[0]      = slot->io_off[0];
    fi.fi_u32[1]      = slot->io_off[1];
    fi.fi_u32[2]      = slot->io_off[2];
    fi.fi_pitch[0]    = slot->pitch[0];
    fi.fi_pitch[1]    = slot->pitch[1];
    fi.fi_pitch[2]    = slot->pitch[2];
    fi.fi_ref_release = h264_cell_slot_release;
    fi.fi_ref_aux     = slot;

    h264_update_metainfo(hd, w, h, bit_depth, 1);
    hd->stat_cell_frames++;

    if (!hd->stream_logged) {
      hd->stream_logged = 1;
      uint32_t sfree = 0, hused = 0;
      h264_get_mem_mb(&sfree, &hused);
      TRACE(TRACE_INFO, "PS3_H264",
            "[STREAM] %dx%d fmt=%d (%dbit) prof=%d lvl=%d refs=%d cs=%d fps=%d/%d engine=CELL y_io=0x%08x pitch=%d/%d src_ls=%d/%d sys=%uMB heap=%uMB",
            w, h, (int)frame->format, bit_depth, hd->profile, hd->level, ctx->refs,
            (int)ctx->colorspace, ctx->framerate.num, ctx->framerate.den,
            (unsigned)slot->io_off[0], (int)slot->pitch[0], (int)slot->pitch[1],
            frame->linesize[0], frame->linesize[1], sfree, hused);
    }

    if (video_deliver_frame(vd, &fi) != 0)
      h264_cell_slot_release(slot);
    hd->win_dlv_us += (uint64_t)(arch_get_ts() - dlv_t0);
    return;
  }

  /* Avoid switching GLW video engine mid-stream if CELL pool is already active */
  if (hd->cell_pool != NULL) {
    if ((hd->mp == NULL || !cancellable_is_cancelled(hd->mp->mp_cancellable)) &&
        (hd->stat_cell_timeouts & 15u) == 1u) {
      int64_t now_us = arch_get_ts();
      int64_t glw_ts = glw_ps3_last_frame_us;
      uint32_t glw_age_ms = (glw_ts > 0 && now_us > glw_ts) ? (uint32_t)((now_us - glw_ts) / 1000) : 0u;
      uint32_t sfree = 0, hused = 0;
      h264_get_mem_mb(&sfree, &hused);
      TRACE(TRACE_INFO, "PS3_H264",
            "CELL slot pool busy (timeout #%u): %dx%d refs=%d mask=0x%x/%d eof=%d hold=%d vd_hold=%d glw_hb=%u ph=%u age=%ums sys=%uMB heap=%uMB",
            hd->stat_cell_timeouts, w, h,
            pool_refs, (unsigned)busy_mask, hd->cell_pool->num_slots,
            hd->mp ? hd->mp->mp_eof : -1,
            hd->mp ? hd->mp->mp_hold_gate : -1,
            vd ? vd->vd_hold : -1,
            (unsigned)glw_ps3_frame_hb, (unsigned)glw_ps3_phase, glw_age_ms,
            sfree, hused);
    }
    hd->win_dlv_us += (uint64_t)(arch_get_ts() - dlv_t0);
    return;
  }

  /* Fallback: deliver via standard 'LAVC' path (swscale to YUV420P if needed) */
  h264_update_metainfo(hd, w, h, bit_depth, 0);
  hd->stat_lavc_frames++;
  if (!hd->stream_logged) {
    hd->stream_logged = 1;
    uint32_t sfree = 0, hused = 0;
    h264_get_mem_mb(&sfree, &hused);
    TRACE(TRACE_INFO, "PS3_H264",
          "[STREAM] %dx%d fmt=%d (%dbit) prof=%d lvl=%d refs=%d cs=%d engine=LAVC_FALLBACK sys=%uMB heap=%uMB",
          w, h, (int)frame->format, bit_depth, hd->profile, hd->level, ctx->refs,
          (int)ctx->colorspace, sfree, hused);
  }

  fi.fi_type     = 'LAVC';
  fi.fi_pix_fmt  = frame->format;
  fi.fi_avframe  = frame;
  fi.fi_data[0]  = frame->data[0];
  fi.fi_data[1]  = frame->data[1];
  fi.fi_data[2]  = frame->data[2];
  fi.fi_pitch[0] = frame->linesize[0];
  fi.fi_pitch[1] = frame->linesize[1];
  fi.fi_pitch[2] = frame->linesize[2];

  if (frame->format == AV_PIX_FMT_YUV420P) {
    video_deliver_frame(vd, &fi);
  } else {
    if (vd->vd_convert_width != w || vd->vd_convert_height != h) {
      sws_freeContext(vd->vd_sws);
      vd->vd_sws = sws_getContext(w, h, frame->format, w, h, AV_PIX_FMT_YUV420P,
                                  SWS_POINT, NULL, NULL, NULL);
      vd->vd_convert_width  = w;
      vd->vd_convert_height = h;
      av_frame_unref(vd->vd_convert_frame);
      vd->vd_convert_frame->width  = w;
      vd->vd_convert_frame->height = h;
      vd->vd_convert_frame->format = AV_PIX_FMT_YUV420P;
      if (av_frame_get_buffer(vd->vd_convert_frame, 16) < 0)
        return;
    }
    if (vd->vd_sws != NULL) {
      sws_scale(vd->vd_sws, (const uint8_t *const *)frame->data, frame->linesize,
                0, h, vd->vd_convert_frame->data, vd->vd_convert_frame->linesize);
      fi.fi_data[0]  = vd->vd_convert_frame->data[0];
      fi.fi_data[1]  = vd->vd_convert_frame->data[1];
      fi.fi_data[2]  = vd->vd_convert_frame->data[2];
      fi.fi_pitch[0] = vd->vd_convert_frame->linesize[0];
      fi.fi_pitch[1] = vd->vd_convert_frame->linesize[1];
      fi.fi_pitch[2] = vd->vd_convert_frame->linesize[2];
      fi.fi_pix_fmt  = AV_PIX_FMT_YUV420P;
      fi.fi_avframe  = NULL;
      video_deliver_frame(vd, &fi);
    }
  }
  hd->win_dlv_us += (uint64_t)(arch_get_ts() - dlv_t0);
}

static void ps3_h264_flush(media_codec_t *mc, video_decoder_t *vd)
{
  (void)vd;
  if (mc->ctx != NULL) {
    mc->ctx->skip_frame       = AVDISCARD_DEFAULT;
    mc->ctx->skip_loop_filter = AVDISCARD_DEFAULT;
    avcodec_flush_buffers(mc->ctx);
  }
}

static int ps3_h264_full_slice_cb(void *opaque, const ps3_h264_full_slice_desc_t *desc)
{
  ps3_h264_dec_t *hd = (ps3_h264_dec_t *)opaque;
  uint32_t ct = 0, pt = 0, wb = 0;
  int64_t t0 = arch_get_ts();
  int rc = ps3_h264_spu_decode_slice(hd->spu, desc, &ct, &pt, &wb);
  hd->win_spu_rec_us  += (uint64_t)(arch_get_ts() - t0);
  hd->win_cabac_ticks += ct;
  hd->win_pix_ticks   += pt;
  uint32_t kb = wb >> 10;
  hd->win_rec_kb_sum += kb;
  if (kb > hd->win_rec_kb_max)
    hd->win_rec_kb_max = kb;
  hd->win_spu_frames++;
  return rc;
}

static void ps3_h264_close(media_codec_t *mc)
{
  ps3_h264_dec_t *hd = (ps3_h264_dec_t *)mc->opaque;
  if (hd == NULL)
    return;

  h264_log_perf(hd, 1);
  h264_prof_reset(0);

  if (mc->ctx != NULL) {
    ff_ps3_h264_attach_full(mc->ctx, NULL, NULL);
  }

  if (hd->spu != NULL) {
    ps3_h264_spu_destroy(hd->spu);
    hd->spu = NULL;
  }

  if (hd->cell_pool != NULL) {
    hts_mutex_lock(&hd->cell_pool->lock);
    h264_cell_pool_unref_locked(hd->cell_pool);
    hd->cell_pool = NULL;
  }

  av_frame_free(&hd->frame);
  prop_ref_dec(hd->metainfo);
  free(hd);
  mc->opaque = NULL;
}

static void ps3_h264_decode(media_codec_t *mc, video_decoder_t *vd,
                            media_queue_t *mq, media_buf_t *mb, int reqsize)
{
  (void)reqsize;
  ps3_h264_dec_t *hd = (ps3_h264_dec_t *)mc->opaque;
  AVCodecContext *ctx = mc->ctx;

  if (hd->metainfo == NULL && mq != NULL)
    hd->metainfo = prop_ref_inc(mq->mq_prop_codec);

  if (mb->mb_data == NULL || mb->mb_size == 0) {
    avcodec_send_packet(ctx, NULL);
    for (;;) {
      if (hd->mp != NULL && cancellable_is_cancelled(hd->mp->mp_cancellable))
        break;
      avgtime_start(&vd->vd_decode_time);
      int r = avcodec_receive_frame(ctx, hd->frame);
      if (mq != NULL)
        avgtime_stop(&vd->vd_decode_time, mq->mq_prop_decode_avg, mq->mq_prop_decode_peak);
      if (r != 0)
        break;
      h264_deliver_frame(hd, vd, ctx, hd->frame, mc);
      av_frame_unref(hd->frame);
    }
    avcodec_flush_buffers(ctx);
    return;
  }

  copy_mbm_from_mb(&vd->vd_reorder[vd->vd_reorder_ptr], mb);
  mb->mb_pkt.opaque = (void *)(uintptr_t)vd->vd_reorder_ptr;
  vd->vd_reorder_ptr = (vd->vd_reorder_ptr + 1) & VIDEO_DECODER_REORDER_MASK;

  avgtime_start(&vd->vd_decode_time);
  int64_t dec_t0 = arch_get_ts();
  int ret = avcodec_send_packet(ctx, &mb->mb_pkt);
  if (ret == AVERROR(EAGAIN)) {
    for (;;) {
      int r = avcodec_receive_frame(ctx, hd->frame);
      if (mq != NULL)
        avgtime_stop(&vd->vd_decode_time, mq->mq_prop_decode_avg, mq->mq_prop_decode_peak);
      if (r != 0)
        break;
      uint64_t dt = (uint64_t)(arch_get_ts() - dec_t0);
      hd->win_dec_us += dt;
      if (dt > hd->win_dec_max_us)
        hd->win_dec_max_us = dt;
      hd->total_frames++;
      hd->win_frames++;
      h264_deliver_frame(hd, vd, ctx, hd->frame, mc);
      av_frame_unref(hd->frame);
      h264_log_perf(hd, 0);
      avgtime_start(&vd->vd_decode_time);
      dec_t0 = arch_get_ts();
    }
    ret = avcodec_send_packet(ctx, &mb->mb_pkt);
  }

  if (ret < 0 && ret != AVERROR_EOF) {
    if (mq != NULL)
      avgtime_stop(&vd->vd_decode_time, mq->mq_prop_decode_avg, mq->mq_prop_decode_peak);
    return;
  }

  for (;;) {
    int r = avcodec_receive_frame(ctx, hd->frame);
    if (mq != NULL)
      avgtime_stop(&vd->vd_decode_time, mq->mq_prop_decode_avg, mq->mq_prop_decode_peak);
    if (r != 0)
      break;
    uint64_t dt = (uint64_t)(arch_get_ts() - dec_t0);
    hd->win_dec_us += dt;
    if (dt > hd->win_dec_max_us)
      hd->win_dec_max_us = dt;
    hd->total_frames++;
    hd->win_frames++;
    h264_deliver_frame(hd, vd, ctx, hd->frame, mc);
    av_frame_unref(hd->frame);
    h264_log_perf(hd, 0);
    avgtime_start(&vd->vd_decode_time);
    dec_t0 = arch_get_ts();
  }
  sysThreadYield();
}

static int ps3_h264_codec_create(media_codec_t *mc, const media_codec_params_t *mcp,
                                 media_pipe_t *mp)
{
  if (mc->codec_id != AV_CODEC_ID_H264 || mp == NULL || mcp == NULL)
    return 1;

  switch (mcp->profile) {
    case AV_PROFILE_H264_BASELINE:
    case AV_PROFILE_H264_CONSTRAINED_BASELINE:
    case AV_PROFILE_H264_MAIN:
    case AV_PROFILE_H264_EXTENDED:
    case AV_PROFILE_H264_HIGH:
    case AV_PROFILE_H264_HIGH_10:
    case AV_PROFILE_H264_HIGH_10_INTRA:
      break;
    default:
      return 1;
  }

  const AVCodec *codec = avcodec_find_decoder(AV_CODEC_ID_H264);
  if (codec == NULL)
    return 1;

  ps3_h264_dec_t *hd = calloc(1, sizeof(*hd));
  if (hd == NULL)
    return 1;
  hd->mp      = mp;
  hd->profile = mcp->profile;
  hd->level   = mcp->level;

  hd->frame = av_frame_alloc();
  if (hd->frame == NULL) {
    free(hd);
    return 1;
  }

  hd->spu = ps3_h264_spu_create(H264_SPU_MAX_SPES);
  if (hd->spu == NULL) {
    TRACE(TRACE_INFO, "PS3_H264", "SPU pool creation failed; falling back to generic libav");
    av_frame_free(&hd->frame);
    free(hd);
    return 1;
  }

  AVCodecContext *ctx = avcodec_alloc_context3(codec);
  if (ctx == NULL) {
    ps3_h264_spu_destroy(hd->spu);
    av_frame_free(&hd->frame);
    free(hd);
    return 1;
  }

  ctx->codec_id     = AV_CODEC_ID_H264;
  ctx->codec_type   = AVMEDIA_TYPE_VIDEO;
  ctx->thread_count = 1;
  ctx->flags       |= AV_CODEC_FLAG_COPY_OPAQUE;

  if (mcp->width > 0 && mcp->height > 0) {
    ctx->width  = mcp->width;
    ctx->height = mcp->height;
  }
  if (mcp->extradata != NULL && mcp->extradata_size > 0) {
    ctx->extradata = av_mallocz((size_t)mcp->extradata_size + AV_INPUT_BUFFER_PADDING_SIZE);
    if (ctx->extradata != NULL) {
      memcpy(ctx->extradata, mcp->extradata, (size_t)mcp->extradata_size);
      ctx->extradata_size = (int)mcp->extradata_size;
    }
  }

  if (avcodec_open2(ctx, codec, NULL) < 0) {
    TRACE(TRACE_ERROR, "PS3_H264", "avcodec_open2(H.264) failed");
    avcodec_free_context(&ctx);
    ps3_h264_spu_destroy(hd->spu);
    av_frame_free(&hd->frame);
    free(hd);
    return 1;
  }

  ff_ps3_h264_attach_full(ctx, ps3_h264_full_slice_cb, hd);

  hd->win_start_us = arch_get_ts();
  hd->win_start_tb = h264_read_tb();
  h264_prof_reset(1);

  mc->ctx            = ctx;
  mc->opaque         = hd;
  mc->decode         = ps3_h264_decode;
  mc->flush          = ps3_h264_flush;
  mc->close          = ps3_h264_close;
  mc->mc_accelerated = 1;

  uint32_t sfree = 0, hused = 0;
  h264_get_mem_mb(&sfree, &hused);
  TRACE(TRACE_INFO, "PS3_H264",
        "Opened [%s] profile=%d level=%d %ux%u refs=%d sys=%uMB heap=%uMB",
        H264_HI10_BUILD_MARKER, mcp->profile, mcp->level,
        mcp->width, mcp->height, ctx->refs, sfree, hused);
  return 0;
}

/* Registered at priority 115 (after ps3_vdec @ 100 and ps3_hevc @ 110, before libav @ 1000) */
REGISTER_CODEC(NULL, ps3_h264_codec_create, 115);
