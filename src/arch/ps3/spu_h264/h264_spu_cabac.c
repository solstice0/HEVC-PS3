/*
 * Cell SPU H.264 High 10 (10-bit 4:2:0 Progressive) CABAC Syntax Parser
 *
 * Adapted from TEE-Decoder-PS3/h264/common/cabac_slice.c and
 * h264/ps3/spu_cabac/source/main.c (LGPL-2.1-or-later, FFmpeg-derived).
 *
 * Key 10-bit High 10 adaptations:
 *   - Context init QP clipped from (slice_qp - 12) to [0..51]
 *   - mb_qp_delta range [-32..+31], QP wraps modulo 64 (52 + QpBdOffset)
 *   - I_PCM reads 480 raw bytes (384 x 10-bit packed samples)
 *   - Residual exp-Golomb suffix allows k <= 23; |coeff| > int16_t flags
 *     H264_CABAC_ERR_OVERFLOW so PPU transparently falls back for that slice
 *   - Streams 16 KB double-buffered output chunks into a 512 KB lock-free
 *     main-RAM ring with mfc_putf ordering so PPU consumes rows concurrently
 *   - Input ring aliases h264_spu_rec_buf (2 x 8 KB = 16 KB) to save LS
 */
#include <stdint.h>
#include <string.h>
#include <spu_intrinsics.h>
#include <spu_mfcio.h>

#include "h264_cabac_abi.h"
#include "cabac_tables.h"

#ifndef VEC4
#define VEC4(a, b, c, d) ((vec_uint4){ (a), (b), (c), (d) })
#endif

#define LIKELY(x)   __builtin_expect(!!(x), 1)
#define UNLIKELY(x) __builtin_expect(!!(x), 0)
#define INLINE      static inline __attribute__((always_inline))

/* Dedicated 4 x 4 KB input ring (spu_h264_cabac.elf has full 256 KB LS) */
static uint8_t ls_cring[4 * 4096] __attribute__((aligned(128)));
#define CABAC_RING_PTR  (&ls_cring[0])

#define TAG_CJOB   0
#define TAG_CRING  1   /* +0..3 */
#define TAG_COUT   5   /* +0..1 */
#define TAG_CCTRL  7
#define CHUNK      4096u
#define NSLOT      4u
#define RING_BYTES (CHUNK * NSLOT)
#define OUT_VALUES 8192u /* 16 KB */

static h264_cabac_job_t ls_cjob __attribute__((aligned(128)));
static int16_t ls_cout[2][OUT_VALUES] __attribute__((aligned(128)));
static uint32_t ls_ctrl_wr[4] __attribute__((aligned(128)));
static uint32_t ls_ctrl_rd[32] __attribute__((aligned(128)));
static h264_cabac_row_entry_t ls_row_wr[2] __attribute__((aligned(128)));
static uint32_t g_row_end[H264_CABAC_MAX_MB_H];

static uint64_t g_src_ea;
static uint32_t g_src_size, g_src_entered;

static uint64_t g_ring_ea, g_ctrl_ea, g_row_tab_ea, g_row_prog_ea;
static uint32_t g_ring_bytes, g_wr_bytes, g_cached_rd;
static uint32_t g_row_start_wr, g_rd_row, g_mb_w;
static uint32_t g_out_cur, g_out_inflight[2], g_row_slot;
static uint32_t g_aborted;

static inline void wait_tags(uint32_t mask)
{
  mfc_write_tag_mask(mask);
  spu_mfcstat(MFC_TAG_UPDATE_ALL);
}

static void src_fetch(uint32_t c)
{
  uint32_t off = c * CHUNK;
  if (off >= g_src_size)
    return;
  uint32_t n = g_src_size - off;
  if (n > CHUNK)
    n = CHUNK;
  mfc_get(CABAC_RING_PTR + (c & (NSLOT - 1u)) * CHUNK,
          g_src_ea + off, n, TAG_CRING + (c & (NSLOT - 1u)), 0, 0);
}

static void src_start(uint64_t ea, uint32_t size)
{
  g_src_ea = ea;
  g_src_size = size;
  g_src_entered = 0;
  for (uint32_t c = 0; c < NSLOT - 1u; c++)
    src_fetch(c);
  wait_tags(1u << TAG_CRING); /* Wait for chunk 0 explicitly (supports odd/nonzero data_off) */
}

static __attribute__((noinline)) void src_enter(uint32_t c)
{
  if (c > g_src_entered) {
    g_src_entered = c;
    src_fetch(c + NSLOT - 2u);
  }
  wait_tags(1u << (TAG_CRING + (c & (NSLOT - 1u))));
}

static inline uint32_t ring16(uint32_t pos)
{
  if (__builtin_expect((pos & (CHUNK - 1u)) == 0u, 0))
    src_enter(pos / CHUNK);
  uint32_t i = pos & (RING_BYTES - 1u);
  vec_uint4 q = *(const vec_uint4 *)(CABAC_RING_PTR + (i & ~15u));
  return spu_extract(spu_rlqwbyte(q, (int)(i & 15u)), 0) >> 16;
}

static inline uint32_t ring8(uint32_t pos)
{
  if (__builtin_expect((pos & (CHUNK - 1u)) == 0u, 0))
    src_enter(pos / CHUNK);
  uint32_t i = pos & (RING_BYTES - 1u);
  vec_uint4 q = *(const vec_uint4 *)(CABAC_RING_PTR + (i & ~15u));
  return spu_extract(spu_rlqwbyte(q, (int)(i & 15u)), 0) >> 24;
}

#define CABAC_SRC_16(e)   ({ uint32_t w_ = ring16((e)->pos); (e)->pos += 2u; w_; })
#define CABAC_SRC_BYTE(e) ({ uint32_t b_ = ring8((e)->pos);  (e)->pos += 1u; b_; })

static void ctrl_poll_rd(void)
{
  mfc_get(ls_ctrl_rd, g_ctrl_ea + 128u, 16u, TAG_CCTRL, 0, 0);
  wait_tags(1u << TAG_CCTRL);
  if (ls_ctrl_rd[1])
    g_aborted = 1u;
  if (g_row_prog_ea) {
    /* Advance cached_rd over completed pixel rows (row_prog[r] publishes mb_w on both slots) */
    while (g_rd_row < (uint32_t)ls_cjob.mb_height && g_row_end[g_rd_row] != 0u) {
      uint64_t pea = g_row_prog_ea + (uint64_t)g_rd_row * 128u;
      mfc_get(ls_ctrl_rd, pea, 32u, TAG_CCTRL, 0, 0);
      wait_tags(1u << TAG_CCTRL);
      if (ls_ctrl_rd[0] >= g_mb_w && ls_ctrl_rd[4] >= g_mb_w) {
        g_cached_rd = g_row_end[g_rd_row];
        g_rd_row++;
      } else {
        break;
      }
    }
  } else {
    g_cached_rd = ls_ctrl_rd[0];
  }
}

static void out_flush(int16_t **wp, int16_t **end, uint32_t mbs_done, int publish_row, int row_idx, uint32_t row_err)
{
  uint32_t cur = g_out_cur;
  int16_t *buf = ls_cout[cur];
  uint32_t bytes = (uint32_t)((uint8_t *)(*wp) - (uint8_t *)buf);

  if (bytes) {
    /* Wait for ring space if needed */
    while ((g_wr_bytes + bytes) - g_cached_rd > g_ring_bytes) {
      ctrl_poll_rd();
      if (g_aborted) {
        *wp = ls_cout[cur];
        *end = ls_cout[cur] + OUT_VALUES;
        return;
      }
      uint32_t s = (uint32_t)spu_readch(SPU_RdDec);
      while ((s - (uint32_t)spu_readch(SPU_RdDec)) < 160u)
        ;
    }

    /* Wait for the previous chunk on the other tag before issuing mfc_putf on this tag,
       guaranteeing strict sequential visibility for consumers. */
    uint32_t other = cur ^ 1u;
    if (g_out_inflight[other]) {
      wait_tags(1u << (TAG_COUT + other));
      g_out_inflight[other] = 0;
    }
    if (g_out_inflight[cur]) {
      wait_tags(1u << (TAG_COUT + cur));
      g_out_inflight[cur] = 0;
    }

    uint32_t p = g_wr_bytes & (g_ring_bytes - 1u);
    uint32_t first = g_ring_bytes - p;
    uint32_t tag = TAG_COUT + cur;
    if (first >= bytes) {
      mfc_put(buf, g_ring_ea + p, bytes, tag, 0, 0);
    } else {
      mfc_put(buf, g_ring_ea + p, first, tag, 0, 0);
      mfc_put((uint8_t *)buf + first, g_ring_ea, bytes - first, tag, 0, 0);
    }
    g_wr_bytes += bytes;
    if (!g_row_tab_ea) {
      ls_ctrl_wr[0] = g_wr_bytes;
      ls_ctrl_wr[1] = 0u;
      ls_ctrl_wr[2] = 0u;
      ls_ctrl_wr[3] = mbs_done;
      mfc_putf(ls_ctrl_wr, g_ctrl_ea, 16u, tag, 0, 0);
    }
    g_out_inflight[cur] = 1u;

    g_out_cur = other;
    if (g_out_inflight[other]) {
      wait_tags(1u << (TAG_COUT + other));
      g_out_inflight[other] = 0;
    }
  }

  if (publish_row && g_row_tab_ea && row_idx >= 0 && row_idx < ls_cjob.mb_height) {
    uint32_t prev_tag_mask = 0u;
    if (g_out_inflight[0]) prev_tag_mask |= 1u << (TAG_COUT + 0);
    if (g_out_inflight[1]) prev_tag_mask |= 1u << (TAG_COUT + 1);
    if (prev_tag_mask) {
      wait_tags(prev_tag_mask);
      g_out_inflight[0] = g_out_inflight[1] = 0u;
    }
    g_row_end[row_idx] = g_wr_bytes;
    uint32_t rs = g_row_slot;
    g_row_slot ^= 1u;
    ls_row_wr[rs].off   = g_row_start_wr;
    ls_row_wr[rs].bytes = g_wr_bytes - g_row_start_wr;
    ls_row_wr[rs].done  = row_err ? 2u : 1u;
    ls_row_wr[rs].err   = row_err;
    mfc_put(&ls_row_wr[rs], g_row_tab_ea + (uint64_t)row_idx * sizeof(h264_cabac_row_entry_t),
            16u, TAG_COUT + rs, 0, 0);
    g_out_inflight[rs] = 1u;
    g_row_start_wr = g_wr_bytes;
  }

  *wp = ls_cout[g_out_cur];
  *end = ls_cout[g_out_cur] + OUT_VALUES;
}

/* ---- word helpers ---- */

#define clz32(x) ((uint32_t)__builtin_clz(x))

INLINE uint32_t lt32(uint32_t a, uint32_t b)
{
  return 0u - (uint32_t)(a < b);
}

INLINE uint32_t sel32(uint32_t a, uint32_t b, uint32_t m)
{
  uint32_t r;
  __asm__("selb %0,%1,%2,%3" : "=r"(r) : "r"(a), "r"(b), "r"(m));
  return r;
}

INLINE uint32_t sel32q(uint32_t a, vec_uint4 b, uint32_t m)
{
  uint32_t r;
  __asm__("selb %0,%1,%2,%3" : "=r"(r) : "r"(a), "r"(b), "r"(m));
  return r;
}

#define qw_at(q, n) spu_extract(spu_rlqwbyte((q), (int)(n)), 0)
#define qw4(q)      spu_extract((q), 1)
#define qw8(q)      spu_extract((q), 2)

INLINE uint32_t qw0(vec_uint4 q)
{
  uint32_t r;
  __asm__("" : "=r"(r) : "0"(q));
  return r;
}

INLINE vec_uint4 qv(uint32_t x)
{
  vec_uint4 r;
  __asm__("" : "=r"(r) : "0"(x));
  return r;
}

INLINE uint32_t min32(uint32_t a, uint32_t b)
{
  return sel32(a, b, lt32(b, a));
}

/* ---- arithmetic decoding engine ---- */

typedef struct {
  uint32_t RS, V;
  int32_t  k;
  uint32_t pos;
} engine;

typedef vec_uint4 ctxq;
#define CTXV(p)    qw0(*(p))
#define CTXW(p, v) (*(p) = qv(v))

static ctxq cabac_ctx[CABAC_NCTX] __attribute__((aligned(16)));
#define CTX_AT(off) ((ctxq *)((char *)cabac_ctx + (off)))
#define CTX_C(s)    ((uint32_t)(s) << 4)

static vec_uint4 lps_q[128] __attribute__((aligned(16)));
static vec_uint4 next_q[128] __attribute__((aligned(16)));
#define ROW(tab, c) (*(const vec_uint4 *)((const char *)(tab) + (c)))

static int tables_ready;

static void eng_tables(void)
{
  if (tables_ready)
    return;
  for (int s = 0; s < 128; s++) {
    int p = s >> 1, m = s & 1;
    uint32_t mps = CTX_C(2 * cabac_trans_mps[p] + m);
    uint32_t lps = CTX_C(2 * cabac_trans_lps[p] + (p == 0 ? 1 - m : m));
    uint32_t w[4];
    for (int q = 0; q < 4; q++)
      w[q] = (uint32_t)cabac_range_lps[p][q] << 23;
    lps_q[s]  = VEC4(w[0], w[1], w[2], w[3]);
    next_q[s] = VEC4(mps, lps, 0u - (uint32_t)m, 0u);
  }
  tables_ready = 1;
}

INLINE void eng_refill(engine *e)
{
  uint32_t w = CABAC_SRC_16(e);
  e->V |= w << (7 - e->k);
  e->k += 16;
}

INLINE void eng_start(engine *e, uint32_t bytepos)
{
  e->pos = bytepos;
  e->V = 0;
  e->k = -9;
  if (e->pos & 1u) {
    e->V = CABAC_SRC_BYTE(e) << 24;
    e->k = -1;
  }
  while (e->k < 8)
    eng_refill(e);
  e->RS = 510u << 23;
}

INLINE uint32_t eng_consumed(const engine *e)
{
  return e->pos * 8u - (uint32_t)e->k;
}

INLINE uint32_t eng_dec_c(engine *e, uint32_t c, uint32_t *cn)
{
  vec_uint4 nx = ROW(next_q, c);
  uint32_t lps  = qw_at(ROW(lps_q, c), (e->RS >> 27) & 12u);
  uint32_t nlps = qw4(nx);
  uint32_t vm   = qw8(nx);
  uint32_t rmps = e->RS - lps;
  uint32_t m    = lt32(e->V, rmps);
  uint32_t r    = sel32(lps, rmps, m);
  e->V = sel32(e->V - rmps, e->V, m);
  *cn  = sel32q(nlps, nx, m);
  uint32_t sh = clz32(r);
  e->RS = r << sh;
  e->V <<= sh;
  e->k -= (int32_t)sh;
  if (UNLIKELY(e->k < 8))
    eng_refill(e);
  return ~(vm ^ m);
}

INLINE uint32_t eng_dec_m(engine *e, ctxq *p)
{
  uint32_t cn, b = eng_dec_c(e, CTXV(p), &cn);
  CTXW(p, cn);
  return b;
}

INLINE int eng_decision(engine *e, int ci)
{
  return (int)(eng_dec_m(e, &cabac_ctx[ci]) & 1u);
}

INLINE int eng_bypass(engine *e)
{
  uint32_t half = e->RS >> 1;
  uint32_t m = ~lt32(e->V, half);
  e->V = (e->V - (half & m)) << 1;
  e->k -= 1;
  if (UNLIKELY(e->k < 8))
    eng_refill(e);
  return (int)(m & 1u);
}

INLINE int eng_terminate(engine *e)
{
  uint32_t r = e->RS - (2u << 23);
  if (e->V >= r)
    return 1;
  uint32_t sh = clz32(r);
  e->RS = r << sh;
  e->V <<= sh;
  e->k -= (int32_t)sh;
  if (e->k < 8)
    eng_refill(e);
  return 0;
}

/* ---- slice state ---- */

enum { MBI_SKIP = 1, MBI_INTRA = 2, MBI_I16 = 4, MBI_PCM = 8, MBI_DIRECT = 16, MBI_INXN = 32, MBI_T8 = 64 };

typedef struct {
  uint8_t  flags;
  uint8_t  cbp_l;
  uint8_t  cbp_c;
  uint8_t  cpred_nz;
  uint16_t cbf;
  uint8_t  dc;
  uint8_t  cac;
  uint8_t  refgt0[2];
  uint8_t  pad[6];
  uint8_t  mvd_col[2][2][4];
  uint8_t  mvd_row[2][2][4];
} __attribute__((aligned(16))) mb_nb;

typedef struct {
  const h264_cabac_job_t *p;
  int16_t *wp, *end;
  int slice_type, mb_w, qp, last_dqp_nz, addr, mb_x, mb_y;
  int availA, availB;
  const mb_nb *A, *B;
  mb_nb left;
  mb_nb top[H264_CABAC_MAX_MB_W];
  int intra;
  uint16_t cbf;
  uint8_t dc, cac;
  uint8_t ref[2];
  uint8_t mvd[2][2][16] __attribute__((aligned(16)));
  int error;
} slice_st;

static slice_st ls_csl __attribute__((aligned(128)));

#define DEC(ci)  eng_decision(E, (ci))
#define BYP()    eng_bypass(E)
#define TERM()   eng_terminate(E)

static void init_contexts(slice_st *s)
{
  const int8_t (*mn)[2] = cabac_init_mn[s->slice_type == H264_CABAC_SLICE_I ? 0 : 1 + s->p->cabac_init_idc];
  int qp_bd_off = 6 * (s->p->bit_depth - 8); /* 12 for 10-bit */
  int qp = s->p->slice_qp - qp_bd_off;
  if (qp < 0) qp = 0;
  if (qp > 51) qp = 51;

  for (int i = 0; i < CABAC_NCTX; i++) {
    int pre = ((mn[i][0] * qp) >> 4) + mn[i][1];
    pre = pre < 1 ? 1 : (pre > 126 ? 126 : pre);
    CTXW(&cabac_ctx[i], CTX_C(pre <= 63 ? 2 * (63 - pre) : 2 * (pre - 64) + 1));
  }
}

/* ---- syntax elements ---- */

INLINE int i16_rest(engine *E, int b, int islice)
{
  int t = 12 * DEC(b + 1);
  if (DEC(b + 2))
    t += 4 + 4 * DEC(b + 2 + islice);
  t += 2 * DEC(b + 3 + islice);
  t += DEC(b + 3 + 2 * islice);
  return t;
}

INLINE int intra_suffix(engine *E, int base)
{
  if (!DEC(base))
    return 0;
  if (TERM())
    return 25;
  return 1 + i16_rest(E, base, 0);
}

INLINE int mb_type_i(slice_st *s, engine *E)
{
  int inc = (s->availA && !(s->A->flags & MBI_INXN)) + (s->availB && !(s->B->flags & MBI_INXN));
  if (!DEC(3 + inc))
    return 0;
  if (TERM())
    return 25;
  return 1 + i16_rest(E, 5, 1);
}

INLINE int mb_type_p(engine *E)
{
  if (!DEC(14)) {
    if (!DEC(15))
      return 3 * DEC(16);
    return 2 - DEC(17);
  }
  return 5 + intra_suffix(E, 17);
}

INLINE int mb_type_b(slice_st *s, engine *E)
{
  int inc = (s->availA && !(s->A->flags & MBI_DIRECT)) + (s->availB && !(s->B->flags & MBI_DIRECT));
  if (!DEC(27 + inc))
    return 0;
  if (!DEC(30))
    return 1 + DEC(32);
  int bits = DEC(31) << 3;
  bits |= DEC(32) << 2;
  bits |= DEC(32) << 1;
  bits |= DEC(32);
  if (bits < 8)
    return bits + 3;
  if (bits == 13)
    return 23 + intra_suffix(E, 32);
  if (bits == 14)
    return 11;
  if (bits == 15)
    return 22;
  bits = (bits << 1) | DEC(32);
  return bits - 4;
}

INLINE int sub_type_p(engine *E)
{
  if (DEC(21)) return 0;
  if (!DEC(22)) return 1;
  if (DEC(23)) return 2;
  return 3;
}

INLINE int sub_type_b(engine *E)
{
  if (!DEC(36)) return 0;
  if (!DEC(37)) return 1 + DEC(39);
  int t = 3;
  if (DEC(38)) {
    if (DEC(39))
      return 11 + DEC(39);
    t += 4;
  }
  t += 2 * DEC(39);
  t += DEC(39);
  return t;
}

INLINE int ref_idx(slice_st *s, engine *E, int list, int b8)
{
  int x8 = b8 & 1, y8 = b8 >> 1;
  int a = x8 ? (s->ref[list] >> (b8 - 1)) & 1 : (s->availA ? (s->A->refgt0[list] >> (b8 + 1)) & 1 : 0);
  int b = y8 ? (s->ref[list] >> (b8 - 2)) & 1 : (s->availB ? (s->B->refgt0[list] >> (b8 + 2)) & 1 : 0);
  int ci = 54 + a + 2 * b, ref = 0;
  while (DEC(ci)) {
    ref++;
    ci = ci < 58 ? 58 : 59;
    if (ref >= 32) {
      s->error = H264_CABAC_ERR_REF;
      return 0;
    }
  }
  return ref;
}

INLINE int mvd_comp(slice_st *s, engine *E, int base, int amvd, int *absv)
{
  if (!DEC(base + (amvd < 3 ? 0 : amvd > 32 ? 2 : 1))) {
    *absv = 0;
    return 0;
  }
  int v = 1, ci = base + 3;
  while (v < 9 && DEC(ci)) {
    if (v < 4) ci++;
    v++;
  }
  if (v >= 9) {
    int k = 3;
    while (BYP()) {
      v += 1 << k;
      if (++k > 24) {
        s->error = H264_CABAC_ERR_MVD;
        *absv = 0;
        return 0;
      }
    }
    while (k--)
      v += BYP() << k;
  }
  *absv = v;
  return BYP() ? -v : v;
}

static const uint8_t mvd_mask_mb[3][2][16] __attribute__((aligned(16))) = {
  { { 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF }, { 0 } },
  { { 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0,0,0,0,0,0,0,0 }, { 0,0,0,0,0,0,0,0,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF } },
  { { 0xFF,0xFF,0,0,0xFF,0xFF,0,0,0xFF,0xFF,0,0,0xFF,0xFF,0,0 }, { 0,0,0xFF,0xFF,0,0,0xFF,0xFF,0,0,0xFF,0xFF,0,0,0xFF,0xFF } },
};
static const uint8_t mvd_mask_sub[4][4][16] __attribute__((aligned(16))) = {
  { { 0xFF,0xFF,0,0,0xFF,0xFF,0,0,0,0,0,0,0,0,0,0 }, { 0 }, { 0 }, { 0 } },
  { { 0xFF,0xFF,0,0,0,0,0,0,0,0,0,0,0,0,0,0 }, { 0,0,0,0,0xFF,0xFF,0,0,0,0,0,0,0,0,0,0 }, { 0 }, { 0 } },
  { { 0xFF,0,0,0,0xFF,0,0,0,0,0,0,0,0,0,0,0 }, { 0,0xFF,0,0,0,0xFF,0,0,0,0,0,0,0,0,0,0 }, { 0 }, { 0 } },
  { { 0xFF,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0 }, { 0,0xFF,0,0,0,0,0,0,0,0,0,0,0,0,0,0 }, { 0,0,0,0,0xFF,0,0,0,0,0,0,0,0,0,0,0 }, { 0,0,0,0,0,0xFF,0,0,0,0,0,0,0,0,0,0 } },
};

INLINE vec_uint4 splat_byte(uint32_t v)
{
  return spu_shuffle(spu_promote(v, 0), spu_promote(v, 0), (vec_uchar16)spu_splats((unsigned char)3));
}

INLINE void mvd_part(slice_st *s, engine *E, int list, int x, int y, const uint8_t *mk, int shift, int16_t **mp)
{
  vec_uint4 mask = spu_rlmaskqwbyte(*(const vec_uint4 *)mk, -shift);
  for (int c = 0; c < 2; c++) {
    int a = x ? s->mvd[list][c][y * 4 + x - 1] : (s->availA ? s->A->mvd_col[list][c][y] : 0);
    int b = y ? s->mvd[list][c][(y - 1) * 4 + x] : (s->availB ? s->B->mvd_row[list][c][x] : 0);
    int absv, v = mvd_comp(s, E, c ? 47 : 40, a + b, &absv);
    uint32_t clip = (uint32_t)(absv > 64 ? 64 : absv);
    vec_uint4 *q = (vec_uint4 *)s->mvd[list][c];
    *q = spu_sel(*q, splat_byte(clip), mask);
    *(*mp)++ = (int16_t)v;
  }
}

INLINE int cbp_luma(slice_st *s, engine *E)
{
  int a = s->availA ? s->A->cbp_l : 15, b = s->availB ? s->B->cbp_l : 15, cbp = 0;
  cbp |= DEC(73 + !((a >> 1) & 1) + 2 * !((b >> 2) & 1));
  cbp |= DEC(73 + !(cbp & 1) + 2 * !((b >> 3) & 1)) << 1;
  cbp |= DEC(73 + !((a >> 3) & 1) + 2 * !(cbp & 1)) << 2;
  cbp |= DEC(73 + !((cbp >> 2) & 1) + 2 * !((cbp >> 1) & 1)) << 3;
  return cbp;
}

INLINE int cbp_chroma(slice_st *s, engine *E)
{
  int a = s->availA ? s->A->cbp_c : 0, b = s->availB ? s->B->cbp_c : 0;
  if (!DEC(77 + (a > 0) + 2 * (b > 0)))
    return 0;
  return 1 + DEC(81 + (a == 2) + 2 * (b == 2));
}

INLINE int t8_flag(slice_st *s, engine *E)
{
  return DEC(399 + (s->availA && (s->A->flags & MBI_T8)) + (s->availB && (s->B->flags & MBI_T8)));
}

INLINE int chroma_pred(slice_st *s, engine *E)
{
  int inc = (s->availA && s->A->cpred_nz) + (s->availB && s->B->cpred_nz);
  if (!DEC(64 + inc)) return 0;
  if (!DEC(67)) return 1;
  return DEC(67) ? 3 : 2;
}

INLINE int qp_delta(slice_st *s, engine *E, int max_qp)
{
  int ci = 60 + s->last_dqp_nz, v = 0;
  while (DEC(ci)) {
    ci = ci < 62 ? 62 : 63;
    if (++v > 2 * max_qp) {
      s->error = H264_CABAC_ERR_QP;
      return 0;
    }
  }
  return (v & 1) ? (v + 1) >> 1 : -((v + 1) >> 1);
}

/* ---- residual ---- */

static const uint16_t sig_base[6]  = { 105 + 0, 105 + 15, 105 + 29, 105 + 44, 105 + 47, 402 };
static const uint16_t last_base[6] = { 166 + 0, 166 + 15, 166 + 29, 166 + 44, 166 + 47, 417 };
static const uint16_t abs_base[6]  = { 227 + 0, 227 + 10, 227 + 20, 227 + 30, 227 + 39, 426 };
static const uint8_t  cbf_base[5]  = { 85 + 0, 85 + 4, 85 + 8, 85 + 12, 85 + 16 };

#define DECM(e, off) eng_dec_m((e), CTX_AT(off))

INLINE uint32_t sig16(engine *e, uint32_t os, uint32_t ol, uint32_t nm1)
{
  uint32_t mask = 0, bit = 1, st = 0, more, off = os, c = CTXV(CTX_AT(os));
  const uint32_t endbit = 1u << nm1;
  do {
    uint32_t cS = CTXV(CTX_AT(os + 16)), cL = CTXV(CTX_AT(ol)), cn;
    uint32_t bm = eng_dec_c(e, c, &cn);
    CTXW(CTX_AT(off), cn);
    uint32_t nst = bm & ~st;
    uint32_t adv16 = ~bm & 16u;
    more = ~(st & bm);
    mask |= bit & nst;
    off = sel32(os + 16, ol, nst);
    c = sel32(cS, cL, nst);
    st = nst;
    os += adv16;
    ol += adv16;
    bit <<= adv16 >> 4;
  } while (more & lt32(bit, endbit));
  return mask | (endbit & more);
}

static const uint32_t ctx64_off[2][65] = {
#define S(i) ((402 + (i)) * 16)
  { S(0),S(1),S(2),S(3),S(4),S(5),S(5),S(4),S(4),S(3),S(3),S(4),S(4),S(4),S(5),S(5),
    S(4),S(4),S(4),S(4),S(3),S(3),S(6),S(7),S(7),S(7),S(8),S(9),S(10),S(9),S(8),S(7),
    S(7),S(6),S(11),S(12),S(13),S(11),S(6),S(7),S(8),S(9),S(14),S(10),S(9),S(8),S(6),S(11),
    S(12),S(13),S(11),S(6),S(9),S(14),S(10),S(9),S(11),S(12),S(13),S(11),S(14),S(10),S(12),S(0),S(0) },
#undef S
#define L(i) ((417 + (i)) * 16)
  { L(0),L(1),L(1),L(1),L(1),L(1),L(1),L(1),L(1),L(1),L(1),L(1),L(1),L(1),L(1),L(1),
    L(2),L(2),L(2),L(2),L(2),L(2),L(2),L(2),L(2),L(2),L(2),L(2),L(2),L(2),L(2),L(2),
    L(3),L(3),L(3),L(3),L(3),L(3),L(3),L(3),L(4),L(4),L(4),L(4),L(4),L(4),L(4),L(4),
    L(5),L(5),L(5),L(5),L(6),L(6),L(6),L(6),L(7),L(7),L(7),L(7),L(8),L(8),L(8),L(8),L(8) },
#undef L
};

INLINE uint32_t sig64_half(engine *e, uint32_t *pi, uint32_t *cur, uint32_t *pst, uint32_t *pmore, uint32_t iend)
{
  uint32_t mask = 0, bit = 1, st = *pst, i = *pi, c = *cur, more;
  uint32_t S = ctx64_off[0][i + 1], L = ctx64_off[1][i];
  do {
    uint32_t Sn = ctx64_off[0][i + 2], Ln = ctx64_off[1][i + 1];
    uint32_t bm = DECM(e, c);
    uint32_t nst = bm & ~st, advm = ~bm;
    more = ~(st & bm);
    mask |= bit & nst;
    c = sel32(S, L, nst);
    S = sel32(S, Sn, advm);
    L = sel32(L, Ln, advm);
    st = nst;
    i += advm & 1u;
    bit <<= advm & 1u;
  } while (more & lt32(i, iend));
  *pi = i;
  *cur = c;
  *pst = st;
  *pmore = more;
  return mask;
}

INLINE int levels32(engine *e, uint32_t oab, int16_t *blk, uint32_t mask, int base, uint32_t *pgt1, uint32_t *peq1)
{
  uint32_t gt1 = *pgt1, eq1 = *peq1, gt1m = 0u - (uint32_t)(gt1 != 0);
  int cnt = 0;
  while (mask) {
    uint32_t p = 31u - clz32(mask), lvl = 1u;
    uint32_t inc = sel32(min32(eq1 + 1u, 4u), 0u, gt1m);
    mask &= ~(1u << p);
    uint32_t bm = DECM(e, oab + (inc << 4));
    if (UNLIKELY(bm)) {
      ctxq *pc = CTX_AT(oab + ((5u + min32(gt1, 4u)) << 4));
      uint32_t c = CTXV(pc), pre = 1u, b;
      do {
        b = eng_dec_c(e, c, &c);
        pre -= b;
      } while (b && pre < 14u);
      CTXW(pc, c);
      if (UNLIKELY(pre == 14u)) {
        int k = 0;
        while (eng_bypass(e)) {
          pre += 1u << k;
          if (++k > 23) /* 10-bit: FFmpeg allows j < 16 + 7 */
            return -1;
        }
        while (k--)
          pre += (uint32_t)eng_bypass(e) << k;
      }
      lvl = pre + 1u;
    }
    gt1 -= bm;
    eq1 += bm + 1u;
    gt1m |= bm;
    uint32_t sign = 0u - (uint32_t)eng_bypass(e);
    if (UNLIKELY(lvl > 32767u && !(lvl == 32768u && sign)))
      return -2; /* H264_CABAC_ERR_OVERFLOW */
    blk[base + (int)p] = (int16_t)((lvl ^ sign) - sign);
    cnt++;
  }
  *pgt1 = gt1;
  *peq1 = eq1;
  return cnt;
}

INLINE void res16(slice_st *s, engine *E, int sb, int lb, int ab, int16_t *blk, int off, int n)
{
  uint32_t gt1 = 0, eq1 = 0;
  uint32_t mask = sig16(E, (uint32_t)sb << 4, (uint32_t)lb << 4, (uint32_t)n - 1u);
  int cnt = levels32(E, (uint32_t)ab << 4, blk, mask, off, &gt1, &eq1);
  if (UNLIKELY(cnt < 0))
    s->error = (cnt == -2) ? H264_CABAC_ERR_OVERFLOW : H264_CABAC_ERR_LEVEL;
}

INLINE void res64(slice_st *s, engine *E, int16_t *blk)
{
  uint32_t i = 0, cur = ctx64_off[0][0], st = 0, more = ~0u, hi = 0, gt1 = 0, eq1 = 0;
  uint32_t lo = sig64_half(E, &i, &cur, &st, &more, 32u);
  if (more) {
    hi = sig64_half(E, &i, &cur, &st, &more, 63u);
    hi |= (1u << 31) & more;
  }
  int c1 = levels32(E, 426u * 16u, blk, hi, 32, &gt1, &eq1);
  if (UNLIKELY(c1 < 0)) {
    s->error = (c1 == -2) ? H264_CABAC_ERR_OVERFLOW : H264_CABAC_ERR_LEVEL;
    return;
  }
  int c0 = levels32(E, 426u * 16u, blk, lo, 0, &gt1, &eq1);
  if (UNLIKELY(c0 < 0))
    s->error = (c0 == -2) ? H264_CABAC_ERR_OVERFLOW : H264_CABAC_ERR_LEVEL;
}

INLINE int cbf_luma4x4(slice_st *s, engine *E, int cat, int x, int y)
{
  int a = x ? (s->cbf >> (y * 4 + x - 1)) & 1 : (s->availA ? (s->A->cbf >> (y * 4 + 3)) & 1 : s->intra);
  int b = y ? (s->cbf >> ((y - 1) * 4 + x)) & 1 : (s->availB ? (s->B->cbf >> (12 + x)) & 1 : s->intra);
  return DEC(cbf_base[cat] + a + 2 * b);
}

INLINE int cbf_dc(slice_st *s, engine *E, int cat, int bit)
{
  int a = s->availA ? (s->A->dc >> bit) & 1 : s->intra;
  int b = s->availB ? (s->B->dc >> bit) & 1 : s->intra;
  return DEC(cbf_base[cat] + a + 2 * b);
}

INLINE int cbf_chroma_ac(slice_st *s, engine *E, int c, int x, int y)
{
  int a = x ? (s->cac >> (c * 4 + y * 2)) & 1 : (s->availA ? (s->A->cac >> (c * 4 + y * 2 + 1)) & 1 : s->intra);
  int b = y ? (s->cac >> (c * 4 + x)) & 1 : (s->availB ? (s->B->cac >> (c * 4 + 2 + x)) & 1 : s->intra);
  return DEC(cbf_base[4] + a + 2 * b);
}

#define ZERO(p, n) do { vec_uint4 *q_ = (vec_uint4 *)(void *)(p); \
  for (int z_ = 0; z_ < (n) / 8; z_++) q_[z_] = spu_splats(0u); } while (0)
#define ZEROB(p, bytes) ZERO((int16_t *)(void *)(p), (int)((bytes) / 2))

INLINE void residual(slice_st *s, engine *E, int i16, int t8, int cbp, int16_t **wp)
{
  int16_t *w = *wp;
  int chroma = cbp >> 4;

  if (i16) {
    if (cbf_dc(s, E, 0, 0)) {
      s->dc |= 1;
      ZERO(w, 16);
      res16(s, E, sig_base[0], last_base[0], abs_base[0], w, 0, 16);
      w += 16;
    }
  }
  for (int b8 = 0; b8 < 4; b8++) {
    int bx = (b8 & 1) * 2, by = (b8 >> 1) * 2;
    if (!((cbp >> b8) & 1))
      continue;
    if (t8) {
      ZERO(w, 64);
      res64(s, E, w);
      w += 64;
      s->cbf |= (uint16_t)(0x33u << (by * 4 + bx));
      continue;
    }
    for (int i = 0; i < 4; i++) {
      int x = bx + (i & 1), y = by + (i >> 1);
      int cat = i16 ? 1 : 2;
      if (cbf_luma4x4(s, E, cat, x, y)) {
        s->cbf |= (uint16_t)(1u << (y * 4 + x));
        ZERO(w, 16);
        res16(s, E, sig_base[cat], last_base[cat], abs_base[cat], w, i16, i16 ? 15 : 16);
        w += 16;
      }
    }
  }
  if (chroma) {
    for (int c = 0; c < 2; c++) {
      if (cbf_dc(s, E, 3, 1 + c)) {
        s->dc |= (uint8_t)(2 << c);
        ZERO(w, 8);
        res16(s, E, sig_base[3], last_base[3], abs_base[3], w, 0, 4);
        w += 8;
      }
    }
  }
  if (chroma == 2) {
    for (int c = 0; c < 2; c++) {
      for (int i = 0; i < 4; i++) {
        if (cbf_chroma_ac(s, E, c, i & 1, i >> 1)) {
          s->cac |= (uint8_t)(1u << (c * 4 + i));
          ZERO(w, 16);
          res16(s, E, sig_base[4], last_base[4], abs_base[4], w, 1, 15);
          w += 16;
        }
      }
    }
  }
  *wp = w;
}

/* ---- macroblock layer ---- */

static const uint8_t b_shape[22] = { 0,0,0,0, 1,2,1,2,1,2,1,2,1,2,1,2,1,2,1,2,1,2 };
static const uint8_t b_pred[22][2] = {
  {0,0},{1,0},{2,0},{3,0}, {1,1},{1,1},{2,2},{2,2},{1,2},{1,2},
  {2,1},{2,1},{1,3},{1,3},{2,3},{2,3},{3,1},{3,1},{3,2},{3,2},{3,3},{3,3}
};
static const uint8_t bsub_pred[13]  = { 0,1,2,3, 1,1,2,2,3,3, 1,2,3 };
static const uint8_t bsub_shape[13] = { 0,0,0,0, 1,2,1,2,1,2, 3,3,3 };
static const uint8_t shape_n[4]     = { 1, 2, 2, 4 };
static const uint8_t mb_part[3][2][4] = {
  { {0,0,4,4}, {0,0,0,0} },
  { {0,0,4,2}, {0,2,4,2} },
  { {0,0,2,4}, {2,0,2,4} },
};
static const uint8_t sub_part[4][4][4] = {
  { {0,0,2,2} },
  { {0,0,2,1}, {0,1,2,1} },
  { {0,0,1,2}, {1,0,1,2} },
  { {0,0,1,1}, {1,0,1,1}, {0,1,1,1}, {1,1,1,1} },
};
static const uint8_t part_b8[3][2] = { {15,0}, {3,12}, {5,10} };

static const uint8_t nb_pat[4][16] __attribute__((aligned(16))) = {
  { 3,7,11,15, 19,23,27,31, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80 },
  { 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80, 3,7,11,15, 19,23,27,31 },
  { 12,13,14,15, 28,29,30,31, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80 },
  { 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80, 12,13,14,15, 28,29,30,31 },
};
#define NB_PAT(i) (*(const vec_uchar16 *)nb_pat[i])

static void finish_info(slice_st *s, mb_nb *n)
{
  n->cbf = s->cbf;
  n->dc = s->dc;
  n->cac = s->cac;
  n->refgt0[0] = s->ref[0];
  n->refgt0[1] = s->ref[1];
  const vec_uint4 *q = (const vec_uint4 *)s->mvd;
  vec_uint4 *nq = (vec_uint4 *)n;
  nq[1] = spu_or(spu_shuffle(q[0], q[1], NB_PAT(0)), spu_shuffle(q[2], q[3], NB_PAT(1)));
  nq[2] = spu_or(spu_shuffle(q[0], q[1], NB_PAT(2)), spu_shuffle(q[2], q[3], NB_PAT(3)));
}

INLINE void head_write(slice_st *s, int16_t *h, int type, int cbp, int flags, int cpred,
                       const int32_t *sub, const uint32_t *ref, int nmvd,
                       uint32_t ipl, uint32_t iph, int len)
{
  int32_t r[4];
  for (int k = 0; k < 4; k++)
    r[k] = (int32_t)(((ref[0] >> (8 * k)) & 0xFFu) | (((ref[1] >> (8 * k)) & 0xFFu) << 8));
  vec_short8 *q = (vec_short8 *)h;
  q[0] = (vec_short8){ (short)s->addr, (short)type, (short)cbp, (short)s->qp,
                       (short)flags, (short)cpred, (short)sub[0], (short)sub[1] };
  q[1] = (vec_short8){ (short)sub[2], (short)sub[3], (short)r[0], (short)r[1],
                       (short)r[2], (short)r[3], (short)nmvd, (short)s->cbf };
  q[2] = (vec_short8){ (short)(s->dc | (s->cac << 3)), (short)(ipl & 0xFFFFu), (short)(ipl >> 16),
                       (short)(iph & 0xFFFFu), (short)(iph >> 16), (short)len, 0, 0 };
  q[3] = spu_splats((short)0);
}

INLINE void parse_mb_e(slice_st *s, engine *E, mb_nb *n)
{
  int16_t *h = s->wp, *w = h + H264_MBH_SIZE;
  const h264_cabac_job_t *p = s->p;
  const int max_qp = 51 + 6 * (p->bit_depth - 8);
  int mbt, i16 = 0, inxn = 0, t8 = 0, cbp = 0;
  int dq = 0, cpred = 0, nmvd = 0;
  int32_t sub[4] = { -1, -1, -1, -1 };
  uint32_t ref[2] = { ~0u, ~0u }, ipl = 0, iph = 0;

  ZEROB(n, sizeof(*n));
  s->cbf = 0;
  s->dc = s->cac = 0;
  s->ref[0] = s->ref[1] = 0;
  ZEROB(s->mvd, sizeof(s->mvd));

  if (s->slice_type != H264_CABAC_SLICE_I) {
    int inc = (s->availA && !(s->A->flags & MBI_SKIP)) + (s->availB && !(s->B->flags & MBI_SKIP));
    if (DEC((s->slice_type == H264_CABAC_SLICE_P ? 11 : 24) + inc)) {
      n->flags = (uint8_t)(MBI_SKIP | (s->slice_type == H264_CABAC_SLICE_B ? MBI_DIRECT : 0));
      s->last_dqp_nz = 0;
      head_write(s, h, H264_MBT_SKIP, 0, H264_MBF_OUT_SKIP, 0, sub, ref, 0, 0, 0, H264_MBH_SIZE);
      s->wp = w;
      return;
    }
  }

  if (s->slice_type == H264_CABAC_SLICE_I)
    mbt = mb_type_i(s, E) + 100;
  else if (s->slice_type == H264_CABAC_SLICE_P)
    mbt = mb_type_p(E), mbt = mbt >= 5 ? 100 + mbt - 5 : mbt;
  else
    mbt = mb_type_b(s, E), mbt = mbt >= 23 ? 100 + mbt - 23 : mbt;

  if (mbt >= 100) {
    int it = mbt - 100;
    s->intra = 1;
    n->flags = MBI_INTRA;
    if (it == 25) {
      /* 10-bit 4:2:0 I_PCM = 384 * 10 / 8 = 480 raw bytes */
      uint32_t pos = (eng_consumed(E) + 7u) >> 3;
      uint32_t pcm_bytes = (uint32_t)(384 * p->bit_depth / 8);
      uint8_t *dst_b = (uint8_t *)w;
      n->flags |= MBI_PCM;
      n->cbp_l = 15;
      n->cbp_c = 2;
      s->cbf = 0xFFFF;
      s->dc = 7;
      s->cac = 0xFF;
      E->pos = pos;
      for (uint32_t k = 0; k < pcm_bytes; k++)
        dst_b[k] = (uint8_t)CABAC_SRC_BYTE(E);
      eng_start(E, pos + pcm_bytes);
      w += pcm_bytes / 2u; /* 480 bytes = 240 int16_t (exact 16B multiple) */
      s->last_dqp_nz = 0;
      finish_info(s, n);
      head_write(s, h, mbt, 0, H264_MBF_OUT_PCM, 0, sub, ref, 0, 0, 0, (int)(w - h));
      s->wp = w;
      return;
    }
    if (it == 0) {
      inxn = 1;
      n->flags |= MBI_INXN;
      if (p->transform_8x8_mode)
        t8 = t8_flag(s, E);
      int nb = t8 ? 4 : 16;
      for (int k = 0; k < nb; k++) {
        int m;
        if (DEC(68))
          m = 8;
        else {
          m = DEC(69);
          m |= DEC(69) << 1;
          m |= DEC(69) << 2;
        }
        if (k < 8)
          ipl |= (uint32_t)m << (k * 4);
        else
          iph |= (uint32_t)m << ((k - 8) * 4);
      }
    } else {
      i16 = 1;
      n->flags |= MBI_I16;
      cbp = ((it - 1) >= 12 ? 15 : 0) | ((((it - 1) >> 2) % 3) << 4);
    }
    cpred = chroma_pred(s, E);
    n->cpred_nz = (uint8_t)(cpred != 0);
  } else {
    int16_t *mv = w;
    int no_sub8x8 = 1;
    s->intra = 0;
    if (s->slice_type == H264_CABAC_SLICE_B && mbt == 0) {
      n->flags = MBI_DIRECT;
      if (!p->direct_8x8_inference)
        no_sub8x8 = 0;
    } else if ((s->slice_type == H264_CABAC_SLICE_P && mbt == 3) ||
               (s->slice_type == H264_CABAC_SLICE_B && mbt == 22)) {
      int pred[4], shape[4];
      for (int b8 = 0; b8 < 4; b8++) {
        if (s->slice_type == H264_CABAC_SLICE_P) {
          sub[b8] = sub_type_p(E);
          pred[b8] = 1;
          shape[b8] = sub[b8];
        } else {
          sub[b8] = sub_type_b(E);
          pred[b8] = bsub_pred[sub[b8]];
          shape[b8] = bsub_shape[sub[b8]];
        }
        if (pred[b8] ? (shape[b8] != 0) : !p->direct_8x8_inference)
          no_sub8x8 = 0;
      }
      for (int l = 0; l < 2; l++) {
        int nref = l ? p->num_ref_idx_l1 : p->num_ref_idx_l0;
        for (int b8 = 0; b8 < 4; b8++) {
          int r = 0;
          if (!((pred[b8] >> l) & 1)) continue;
          if (nref > 1) r = ref_idx(s, E, l, b8);
          if (r > 0) s->ref[l] |= (uint8_t)(1u << b8);
          ref[l] = (ref[l] & ~(0xFFu << (8 * b8))) | ((uint32_t)r << (8 * b8));
        }
      }
      for (int l = 0; l < 2; l++)
        for (int b8 = 0; b8 < 4; b8++) {
          int sh = shape[b8];
          if (!((pred[b8] >> l) & 1)) continue;
          for (int k = 0; k < shape_n[sh]; k++) {
            const uint8_t *q = sub_part[sh][k];
            mvd_part(s, E, l, (b8 & 1) * 2 + q[0], (b8 >> 1) * 2 + q[1],
                     mvd_mask_sub[sh][k], (b8 & 1) * 2 + (b8 >> 1) * 8, &mv);
          }
        }
    } else {
      int shape = (s->slice_type == H264_CABAC_SLICE_P) ? (mbt == 0 ? 0 : mbt) : b_shape[mbt];
      int np = shape ? 2 : 1;
      int pr[2];
      pr[0] = (s->slice_type == H264_CABAC_SLICE_P) ? 1 : b_pred[mbt][0];
      pr[1] = (s->slice_type == H264_CABAC_SLICE_P) ? 1 : b_pred[mbt][1];
      for (int l = 0; l < 2; l++) {
        int nref = l ? p->num_ref_idx_l1 : p->num_ref_idx_l0;
        for (int k = 0; k < np; k++) {
          int r = 0, first = (shape == 2) ? k : (2 * k);
          int cover = part_b8[shape][k];
          if (!((pr[k] >> l) & 1)) continue;
          if (nref > 1) r = ref_idx(s, E, l, first);
          if (r > 0) s->ref[l] |= (uint8_t)cover;
          for (int b8 = 0; b8 < 4; b8++)
            if ((cover >> b8) & 1)
              ref[l] = (ref[l] & ~(0xFFu << (8 * b8))) | ((uint32_t)r << (8 * b8));
        }
      }
      for (int l = 0; l < 2; l++)
        for (int k = 0; k < np; k++) {
          const uint8_t *q = mb_part[shape][k];
          if ((pr[k] >> l) & 1)
            mvd_part(s, E, l, q[0], q[1], mvd_mask_mb[shape][k], 0, &mv);
        }
    }
    nmvd = (int)((mv - w) / 2);
    while ((mv - w) & 7)
      *mv++ = 0;
    w = mv;
    cbp = cbp_luma(s, E) | (cbp_chroma(s, E) << 4);
    if ((cbp & 15) && p->transform_8x8_mode && no_sub8x8)
      t8 = t8_flag(s, E);
  }
  if (inxn)
    cbp = cbp_luma(s, E) | (cbp_chroma(s, E) << 4);

  if (cbp || i16) {
    dq = qp_delta(s, E, max_qp);
    int min_dq = -(26 + 3 * (p->bit_depth - 8));
    int max_dq =   25 + 3 * (p->bit_depth - 8);
    if (dq < min_dq || dq > max_dq)
      s->error = H264_CABAC_ERR_QP;
    s->qp += dq;
    if (s->qp < 0) s->qp += max_qp + 1;
    if (s->qp > max_qp) s->qp -= max_qp + 1;
    residual(s, E, i16, t8, cbp, &w);
  }
  s->last_dqp_nz = (dq != 0);

  if (t8)
    n->flags |= MBI_T8;
  n->cbp_l = (uint8_t)(cbp & 15);
  n->cbp_c = (uint8_t)(cbp >> 4);
  finish_info(s, n);
  head_write(s, h, mbt, cbp, t8 ? H264_MBF_OUT_T8 : 0, cpred, sub, ref, nmvd, ipl, iph, (int)(w - h));
  s->wp = w;
}

uint32_t h264_spu_cabac_run(uint64_t job_ea)
{
  mfc_get(&ls_cjob, job_ea, sizeof(ls_cjob), TAG_CJOB, 0, 0);
  wait_tags(1u << TAG_CJOB);

  const h264_cabac_job_t *p = &ls_cjob;
  if (p->mb_width < 1 || p->mb_width > H264_CABAC_MAX_MB_W || p->mb_height < 1 ||
      (p->slice_type != H264_CABAC_SLICE_I &&
       p->slice_type != H264_CABAC_SLICE_P &&
       p->slice_type != H264_CABAC_SLICE_B) ||
      (p->bit_depth != 8 && p->bit_depth != 10) || (p->data_ea & 15u) || (p->ring_ea & 127u) ||
      (p->ctrl_ea & 127u) || (p->dma_bytes & 15u) || p->dma_bytes == 0u ||
      p->ring_bytes < 16384u || (p->ring_bytes & (p->ring_bytes - 1u))) {
    return H264_CABAC_ERR_BAD_JOB;
  }

  g_ring_ea = p->ring_ea;
  g_ctrl_ea = p->ctrl_ea;
  g_row_tab_ea = p->row_tab_ea;
  g_row_prog_ea = p->row_prog_ea;
  g_ring_bytes = p->ring_bytes;
  g_wr_bytes = 0u;
  g_cached_rd = 0u;
  g_row_start_wr = 0u;
  g_rd_row = 0u;
  g_mb_w = (uint32_t)p->mb_width;
  g_out_cur = 0u;
  g_row_slot = 0u;
  g_out_inflight[0] = g_out_inflight[1] = 0u;
  g_aborted = 0u;
  for (int r = 0; r < p->mb_height; r++)
    g_row_end[r] = 0u;

  slice_st *s = &ls_csl;
  s->p = p;
  s->slice_type = p->slice_type;
  s->mb_w = p->mb_width;
  s->qp = p->slice_qp;
  s->last_dqp_nz = 0;
  s->error = 0;
  s->mb_x = 0;
  s->mb_y = 0;
  s->wp = ls_cout[0];
  s->end = ls_cout[0] + OUT_VALUES;

  eng_tables();
  init_contexts(s);
  src_start(p->data_ea, p->dma_bytes);

  engine eng, *E = &eng;
  eng_start(E, p->data_off);

  int total = p->mb_width * p->mb_height;
  int end = 0;
  uint32_t nmb = 0;
  for (s->addr = 0; s->addr < total; s->addr++) {
    mb_nb cur;
    s->availA = (s->mb_x > 0);
    s->availB = (s->mb_y > 0);
    s->A = &s->left;
    s->B = &s->top[s->mb_x];
    if ((uint32_t)(s->end - s->wp) < H264_CABAC_MB_ROOM) {
      out_flush(&s->wp, &s->end, nmb, 0, -1, 0u);
      if (g_aborted) {
        s->error = H264_CABAC_ERR_ABORTED;
        break;
      }
    }
    parse_mb_e(s, E, &cur);
    nmb++;
    s->left = cur;
    s->top[s->mb_x] = cur;
    if (s->error)
      break;
    end = TERM();
    if (++s->mb_x == s->mb_w) {
      if (g_row_tab_ea) {
        out_flush(&s->wp, &s->end, nmb, 1, s->mb_y, 0u);
        if (g_aborted) {
          s->error = H264_CABAC_ERR_ABORTED;
          break;
        }
      }
      s->mb_x = 0;
      s->mb_y++;
    }
    if (end)
      break;
  }

  if (!s->error && !end)
    s->error = H264_CABAC_ERR_OVERRUN;
  if (!s->error && s->addr != total - 1)
    s->error = H264_CABAC_ERR_OVERRUN;

  if (!g_aborted && s->error == H264_CABAC_OK && !g_row_tab_ea)
    out_flush(&s->wp, &s->end, nmb, 0, -1, 0u);

  uint32_t wait_mask = 15u << TAG_CRING;
  if (g_out_inflight[0]) wait_mask |= 1u << (TAG_COUT + 0);
  if (g_out_inflight[1]) wait_mask |= 1u << (TAG_COUT + 1);
  wait_tags(wait_mask);
  g_out_inflight[0] = g_out_inflight[1] = 0u;

  /* On error, wake any pixel SPE waiting on remaining row_tab entries */
  if (g_row_tab_ea && s->error != H264_CABAC_OK) {
    int ry = (s->mb_y < p->mb_height) ? s->mb_y : (p->mb_height - 1);
    for (int r = ry; r < p->mb_height; r++) {
      uint32_t rs = g_row_slot;
      g_row_slot ^= 1u;
      ls_row_wr[rs].off   = 0u;
      ls_row_wr[rs].bytes = 0u;
      ls_row_wr[rs].done  = 2u;
      ls_row_wr[rs].err   = (uint32_t)s->error;
      mfc_put(&ls_row_wr[rs], g_row_tab_ea + (uint64_t)r * sizeof(h264_cabac_row_entry_t),
              16u, TAG_COUT + rs, 0, 0);
      wait_tags(1u << (TAG_COUT + rs));
    }
  }

  ls_ctrl_wr[0] = g_wr_bytes;
  ls_ctrl_wr[1] = 1u;
  ls_ctrl_wr[2] = (uint32_t)s->error;
  ls_ctrl_wr[3] = nmb;
  mfc_putf(ls_ctrl_wr, g_ctrl_ea, 16u, TAG_CCTRL, 0, 0);
  wait_tags(1u << TAG_CCTRL);

  return (uint32_t)s->error;
}
