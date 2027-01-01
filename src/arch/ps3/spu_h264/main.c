/*
 * Cell SPU H.264 High 10 Worker Entry Point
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
#include <spu_mfcio.h>
#include <sys/spu_event.h>
#include <sys/spu_thread.h>

#include "h264_spu_job.h"
#include "../spu_hevc/spu_dma.h"

void h264_spu_recon_rows(const h264_spu_job_t *j);
void h264_spu_pack_rsx(const h264_spu_job_t *j);
uint32_t h264_spu_pix_rows(const h264_spu_job_t *j);

static h264_spu_job_t ls_job __attribute__((aligned(128)));

static inline uint32_t read_dec(void)
{
  return (uint32_t)spu_readch(SPU_RdDec);
}

int main(uint64_t arg0, uint64_t arg1, uint64_t arg2, uint64_t arg3)
{
  (void)arg0;
  (void)arg1;
  (void)arg2;
  (void)arg3;

#ifdef __SPU__
  if (spu_readch(SPU_RdDec) == 0u)
    spu_writech(SPU_WrDec, 0xFFFFFFFFu);
#endif

  for (;;) {
    uint32_t hi = spu_read_in_mbox();
    uint32_t lo = spu_read_in_mbox();
    uint64_t job_ea = ((uint64_t)hi << 32) | (uint64_t)lo;

    if (job_ea == 0ULL)
      break;

    uint32_t t0 = read_dec();
    spu_dma_get_sync(&ls_job, job_ea, sizeof(ls_job), SPU_DMA_TAG);

    if (ls_job.cmd == H264_SPU_CMD_STOP)
      break;

    uint32_t status = 0;
    switch (ls_job.cmd) {
      case H264_SPU_CMD_RECON_ROWS:
        h264_spu_recon_rows(&ls_job);
        break;
      case H264_SPU_CMD_PACK_RSX:
        h264_spu_pack_rsx(&ls_job);
        break;
      case H264_SPU_CMD_PIX_ROWS:
        status = h264_spu_pix_rows(&ls_job);
        break;
      default:
        status = 1;
        break;
    }

    uint32_t t1 = read_dec();
    uint32_t elapsed = t0 - t1;

    mfc_sync(0);
    spu_dsync();
    spu_thread_send_event(H264_SPU_EVENT_PORT, h264_spu_answer(ls_job.seq, status), elapsed);
  }

  spu_thread_exit(0);
  return 0;
}
