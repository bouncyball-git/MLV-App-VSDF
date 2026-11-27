/* From debayerlab (https://github.com/bouncyball-git/debayerlab), c/vsdf.c, as it is there: the files its
 * comments name (web/lib/vsdf.js, PAPER.md, tools/c-check.js) are that project's. */
/* VSDF in C (vsdf.h). The passes are the shaders' (web/js/vsdf-webgl.js), with their names:
 *
 *   fuDiff      the square root of each sample, and the 3-sample estimates of green minus the
 *               line's other colour along the row and along the column
 *   fuRough     an arm's roughness (the change of a 3-sample estimate to the next pixel, the
 *               one-sided candidates' roughness, is taken in fuGreen from what it has loaded)
 *   fuArea      the area's colour and the limit test's sums, of red and blue pixels (a place a
 *   fuAreaSum   2x2 block of the mosaic), summed over the blocks around: one pass here
 *   fuGreen     green at red and blue from ten candidates
 *   fuShrink    the detail green borrowed weighed against its noise (params->shrink)
 *   fuRb        red at blue and blue at red
 *   fuFinal     red and blue at green, and everything out of the square root
 *
 * What each is for is said in web/lib/vsdf.js and in PAPER.md; the comments here say what the C
 * does differently from a shader.
 *
 * Planes. Every plane is the frame with a border of PAD pixels around it, filled with the plane's
 * own values mirrored at the frame's edges (a shader's lookup at a mirrored position); a pass
 * computes the frame's pixels and the border is filled after it. So no loop tests for an edge.
 *
 * Vectors. The arithmetic is written once, on `vf`: four floats (SSE4.1, NEON), eight (AVX2) or
 * one (plain C). On x86 it is compiled twice, for SSE4.1 and for AVX2, and the processor is asked
 * which to run; every kind gives the same picture, to the bit.
 * A row is worked on VW pixels at a time; where a pass concerns red and blue pixels only, which
 * are every second pixel of a row, a vector holds VW such pixels (v_load2 reads every second
 * float). A vector may reach past the row's end into the border: what it reads there is the
 * mirrored picture, and what it writes there the border's filling replaces.
 *
 * Memory. A 22-megapixel frame's planes are far larger than the caches, and what limits the speed
 * is how many bytes pass between them and the memory: so a plane's rows are written past the
 * caches (v_stream), a value kept at red and blue pixels only has a plane of half the width, and
 * the area sums keep their windows' rows in a scratch that fits the cache.
 *
 * The file includes itself: once as the file, and inside that once per kind of vector for the part
 * under VSDF_KERNEL (the vectors' functions and the passes).
 */
#ifndef VSDF_KERNEL   /* ====== the file ================================================================ */

#include "vsdf.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

/* --- The vectors --------------------------------------------------------------------------------
 *
 * Which kinds are compiled is decided by the processor the file is compiled for, never by a
 * compiler flag that may be missing: x86 gets SSE4.1 and AVX2, 64-bit ARM gets NEON, anything else
 * does not compile. Plain C is built only where VSDF_NO_SIMD asks for it by name (the check's
 * second build). So a build cannot end up without vectors unnoticed.
 *
 * x86: both kinds are compiled whatever the build's flags (GCC and clang are told so here, for the
 * functions concerned alone; Microsoft's compiler needs no telling). The processor is asked which
 * it has when the debayer is first run: AVX2 where it and the system have it, else SSE4.1. One
 * without SSE4.1 (none made since 2011) is found out too: vsdf_supported() is 0 and vsdf_demosaic
 * returns VSDF_NO_VECTORS, in place of a crash.
 */
#if defined(VSDF_NO_SIMD)
#define VSDF_PLAIN 1
#elif defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64) || defined(__i386__) || defined(_M_IX86)
#define VSDF_X86 1
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#define VSDF_NEON 1
#include <arm_neon.h>
#else
#error "vsdf.c has vector code for x86 (SSE4.1, AVX2) and 64-bit ARM (NEON) only. To build the plain C version for another processor knowingly (about 1.5 times slower), define VSDF_NO_SIMD."
#endif

/* (a product and a sum stay two operations: one fused into the other rounds once where the
 * shaders and the other kinds of vector round twice) */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

/* What the processor running this has: 0 none of the two, 1 SSE4.1, 2 AVX2 as well (and a system
 * that keeps the wide registers). Asked by code compiled without them: it stands before they are
 * switched on. */
#if defined(VSDF_X86)
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
static void cpu_id(int leaf, int sub, unsigned r[4]) { int v[4]; __cpuidex(v, leaf, sub); for (int k = 0; k < 4; k++) r[k] = (unsigned)v[k]; }
static unsigned long long cpu_xcr0(void) { return _xgetbv(0); }
#else
#include <cpuid.h>
static void cpu_id(int leaf, int sub, unsigned r[4]) { r[0] = r[1] = r[2] = r[3] = 0; if (__get_cpuid_max(0, 0) >= (unsigned)leaf) __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]); }
static unsigned long long cpu_xcr0(void) { unsigned a, d; __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(a), "=d"(d) : "c"(0)); return ((unsigned long long)d << 32) | a; }
#endif
static int cpu_level(void) {
    unsigned r[4];
    cpu_id(1, 0, r);
    if (!((r[2] >> 19) & 1)) return 0;                                   /* SSE4.1 */
    if (!((r[2] >> 27) & 1) || !((r[2] >> 28) & 1)) return 1;            /* the system's say on the registers, AVX */
    if ((cpu_xcr0() & 6) != 6) return 1;                                 /* ...and it keeps them */
    cpu_id(7, 0, r);
    return ((r[1] >> 5) & 1) ? 2 : 1;                                    /* AVX2 */
}
#endif

#ifdef VSDF_TIMING
#include <stdio.h>
#include <time.h>
static double tick_ms(void) { struct timespec t; timespec_get(&t, TIME_UTC); return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6; }
#define TICK(name) do { const double now_ = tick_ms(); fprintf(stderr, "  %-10s %7.2f ms\n", name, now_ - tick_); tick_ = now_; } while (0)
#define TICK_START double tick_ = tick_ms()
#else
#define TICK(name) ((void)0)
#define TICK_START ((void)0)
#endif

/* --- The settings: web/lib/vsdf.js's DEFAULTS, as the shaders have them ------------------------- */

#define F_DECAY 0.7f
#define F_DECAY_NOISE 0.95f
#define F_NK 1.0f
#define F_EK 0.5f
#define F_EPS 1e-4f
#define F_FLOOR 0.002f
#define F_LONG_SCALE 0.1f
#define F_GATE_SHORT 8.0f
#define F_GATE_NOISE 3.0f
#define F_GATE_LONG 8.0f
#define F_PRIOR 3.0f
#define F_PRIOR_TAU 0.5f
#define F_PRIOR_RADIUS 12     /* pixels: 6 blocks */
#define F_PRIOR_EPS 0.003f
#define F_NYQ_RADIUS 6        /* pixels: 3 blocks */
#define F_NYQ_TAU 16.0f
#define F_NYQ_EPS 0.003f

#define PAD 24   /* a plane's border: the furthest a vector reads past a row's end (5 and 16 pixels) and more */
#define HP 16    /* a half-size row's border: the widest sum's reach (6) and a vector's end, and a cache line */

void vsdf_default_params(vsdf_params *p) {
    memset(p, 0, sizeof *p);
    p->wb[0] = p->wb[1] = p->wb[2] = 1.0f;
}

/* What noise makes of the candidates: the sums of their squared weights on a line's samples,
 * green's [0] and the other colour's [1] (web/lib/vsdf.js: lineGains, for the long candidates'
 * weights 1 2 2 2 1). */
typedef struct { double shrt[2], lng[2], pair[2], longStep[2]; } line_gains;
static double d3_at(const double *t, int c) { return ((c & 1) ? 1.0 : -1.0) * (t[c] - 0.5 * (t[c - 1] + t[c + 1])); }
static double long_at(const double *t, int c) {
    return (2.0 * d3_at(t, c) + 2.0 * (d3_at(t, c - 1) + d3_at(t, c + 1)) + 1.0 * (d3_at(t, c - 2) + d3_at(t, c + 2))) / 8.0;
}
static void gains_of(line_gains *g) {
    enum { N = 41, MID = 20 };
    double t[N];
    memset(g, 0, sizeof *g);
    for (int at = 0; at < N; at++) {
        memset(t, 0, sizeof t);
        t[at] = 1.0;
        const int k = (at & 1) ? 0 : 1;   /* green at odd places */
        const double s = d3_at(t, MID - 1), l = long_at(t, MID), p = d3_at(t, MID - 2) - d3_at(t, MID - 1);
        const double ls = long_at(t, MID - 1) - long_at(t, MID + 1);
        g->shrt[k] += s * s; g->lng[k] += l * l; g->pair[k] += p * p; g->longStep[k] += ls * ls;
    }
}

/* --- Planes -------------------------------------------------------------------------------------- */

typedef struct {
    int w, h;          /* the frame */
    int W;             /* a plane's row: w + 2 PAD, and up to whole cache lines */
    int aw, ah, AW;    /* the half-size planes: blocks across and down, and a row (aw + 2 HP) */
    int CW;            /* a row of a plane of red and blue pixels alone (aw + 2 CP) */
} dims;

/* A plane of the red and blue pixels alone: a row's i-th such pixel, at x = off + 2 i (off: the
 * row's first one, 0 or 1), is its [i]. Its border: CR rows, and CP places of which the nearest CM
 * are filled (rb_mirror): what a pass reads of a neighbour beyond the frame. */
#define CP 16
#define CR 4
#define CM 4

/* Zeroed floats at an address 64 divides (a cache line; a plane's rows are whole lines long, so
 * that its pixel 0 of every row is at such an address too). */
static float *floats_new(size_t count) {
    void *base = calloc(count * sizeof(float) + 64 + sizeof(void *), 1);
    if (!base) return NULL;
    float *at = (float *)(((uintptr_t)base + sizeof(void *) + 63) & ~(uintptr_t)63);
    ((void **)at)[-1] = base;
    return at;
}
static void floats_free(float *at) { if (at) free(((void **)at)[-1]); }
static float *plane_new(const dims *d) { return floats_new((size_t)d->W * (size_t)(d->h + 2 * PAD)); }
static float *half_new(const dims *d) { return floats_new((size_t)d->AW * (size_t)(d->ah + 2 * HP)); }
static float *rb_new(const dims *d) { return floats_new((size_t)d->CW * (size_t)(d->h + 2 * CR)); }
/* a plane's pixel (0, 0), and a half-size plane's block (0, 0) */
static inline float *origin(float *p, const dims *d) { return p + (size_t)PAD * d->W + PAD; }
static inline float *half_origin(float *p, const dims *d) { return p + (size_t)HP * d->AW + HP; }
static inline float *rb_origin(float *p, const dims *d) { return p + (size_t)CR * d->CW + CP; }

/* The border filled with the plane's values mirrored at the frame's edges. */
static void mirror(float *plane, const dims *d) {
    float *o = origin(plane, d);
    const int w = d->w, h = d->h, W = d->W;
    for (int y = 0; y < h; y++) {
        float *r = o + (size_t)y * W;
        for (int k = 1; k <= PAD; k++) { r[-k] = r[k]; r[w - 1 + k] = r[w - 1 - k]; }
    }
    for (int k = 1; k <= PAD; k++) {
        memcpy(o + (ptrdiff_t)(-k) * W - PAD, o + (ptrdiff_t)k * W - PAD, (size_t)W * sizeof(float));
        memcpy(o + (ptrdiff_t)(h - 1 + k) * W - PAD, o + (ptrdiff_t)(h - 1 - k) * W - PAD, (size_t)W * sizeof(float));
    }
}

/* The same for a plane of red and blue pixels alone: the pixel at -x is the one at x, the [-i - off]. */
static void rb_mirror(float *plane, const dims *d, int cx, int cy) {
    float *o = rb_origin(plane, d);
    const int w = d->w, h = d->h, CW = d->CW;
    for (int y = 0; y < h; y++) {
        const int off = ((y + cy) ^ cx) & 1, have = (w - off + 1) >> 1;
        float *r = o + (size_t)y * CW;
        for (int i = 1; i <= CM; i++) { r[-i] = r[i - off]; r[have - 1 + i] = r[w - off - have - i]; }
    }
    for (int k = 1; k <= CR; k++) {
        memcpy(o + (ptrdiff_t)(-k) * CW - CP, o + (ptrdiff_t)k * CW - CP, (size_t)CW * sizeof(float));
        memcpy(o + (ptrdiff_t)(h - 1 + k) * CW - CP, o + (ptrdiff_t)(h - 1 - k) * CW - CP, (size_t)CW * sizeof(float));
    }
}

/* The sums over an area of blocks (the area's colour: RP blocks to each side; the limit test: RN)
 * are sliding windows, the block coming in added and the one going out taken off, in 64-bit floats
 * (a sum of 32-bit ones would drift: the area's weights span five orders of magnitude). Along a
 * row first, then down the columns. The rows are worked in BANDS bands, each with its own column
 * windows, so that they can run side by side; the count is fixed, so that the picture does not
 * depend on how many threads there are. A band is worked in strips of STRIP blocks across, a row's
 * window carried from one strip to the next: the rows a column window spans (a thread's scratch)
 * are then short enough to stay in the cache. */
#define BANDS 32
#define STRIP 512
#define RP (F_PRIOR_RADIUS >> 1)
#define RN (F_NYQ_RADIUS >> 1)
#define SLOTS_P (2 * RP + 2)
#define SLOTS_N (2 * RN + 2)

#ifdef _OPENMP
#include <omp.h>
static int threads_now(void) { return omp_get_max_threads(); }
static int thread_here(void) { return omp_get_thread_num(); }
#else
static int threads_now(void) { return 1; }
static int thread_here(void) { return 0; }
#endif

/* Two rows summed along themselves within `radius`, the blocks x0 to x1 (the two side by side: a
 * sum waits for the one before it, and two chains wait no longer than one). `state` holds the two
 * windows where the strip before left them. Beyond a row's ends are its border's zeros. `outA` and
 * `outB` are the strip's: their [0] is block x0. */
static void sum_along(const float *a, const float *b, float *outA, float *outB, int x0, int x1, int radius, double *state) {
    double sa = state[0], sb = state[1];
    int x = x0;
    if (x0 == 0) {
        sa = 0.0; sb = 0.0;
        for (int k = -radius; k <= radius; k++) { sa += a[k]; sb += b[k]; }
        outA[0] = (float)sa; outB[0] = (float)sb;
        x = 1;
    }
    for (; x < x1; x++) {
        sa += (double)a[x + radius] - (double)a[x - radius - 1];
        sb += (double)b[x + radius] - (double)b[x - radius - 1];
        outA[x - x0] = (float)sa; outB[x - x0] = (float)sb;
    }
    state[0] = sa; state[1] = sb;
}

/* A column window's first sum (the `count` rows of `ring` in order), and its step to the next row. */
static void sum_down_first(double *sum, const float *ring, int count, int pitch, int aw, float *out) {
    for (int x = 0; x < aw; x++) sum[x] = 0.0;
    for (int k = 0; k < count; k++) {
        const float *t = ring + (size_t)k * pitch;
        for (int x = 0; x < aw; x++) sum[x] += t[x];
    }
    for (int x = 0; x < aw; x++) out[x] = (float)sum[x];
}
static void sum_down_step(double *sum, const float *in, const float *gone, int aw, float *out) {
    for (int x = 0; x < aw; x++) { sum[x] += (double)in[x] - (double)gone[x]; out[x] = (float)sum[x]; }
}

/* The working memory of frames of one size. */
struct vsdf_context {
    dims d;
    float *plane[5];     /* T, DH, DV, TH, TV */
    float *rb[4];        /* at red and blue pixels: K, Z, GS, KO */
    float *half[6];      /* a block's upper pixel: the area's colour, and how false the row and the column are; its lower pixel's */
    /* a thread's scratch, one after another's: floats (for the area sums a row of the six values
     * with its border and the windows' rows; then a row of the picture) and the column windows' sums */
    int threads;
    size_t scratchFloats, scratchSums, scratchRow;
    float *scratch;
    double *sums;
    float *cntx;
};

void vsdf_destroy(vsdf_context *ctx) {
    if (!ctx) return;
    for (int k = 0; k < 5; k++) floats_free(ctx->plane[k]);
    for (int k = 0; k < 4; k++) floats_free(ctx->rb[k]);
    for (int k = 0; k < 6; k++) floats_free(ctx->half[k]);
    free(ctx->scratch); free(ctx->sums); free(ctx->cntx);
    free(ctx);
}

/* The area sums' scratch for `threads` threads (kept if there is enough already). */
static int scratch_for(vsdf_context *ctx, int threads) {
    if (threads <= ctx->threads) return 1;
    float *f = (float *)realloc(ctx->scratch, (size_t)threads * ctx->scratchFloats * sizeof(float));
    if (f) ctx->scratch = f;
    double *s = (double *)realloc(ctx->sums, (size_t)threads * ctx->scratchSums * sizeof(double));
    if (s) ctx->sums = s;
    if (!f || !s) return 0;
    ctx->threads = threads;
    return 1;
}

vsdf_context *vsdf_create(int width, int height) {
    if (width < 32 || height < 32 || !vsdf_supported()) return NULL;
    vsdf_context *ctx = (vsdf_context *)calloc(1, sizeof *ctx);
    if (!ctx) return NULL;
    dims *d = &ctx->d;
    d->w = width; d->h = height; d->W = (width + 2 * PAD + 15) & ~15;
    d->aw = (width + 1) >> 1; d->ah = (height + 1) >> 1; d->AW = (d->aw + 2 * HP + 15) & ~15;
    d->CW = (d->aw + 2 * CP + 15) & ~15;
    int failed = 0;
    for (int k = 0; k < 5; k++) failed |= !(ctx->plane[k] = plane_new(d));
    for (int k = 0; k < 4; k++) failed |= !(ctx->rb[k] = rb_new(d));
    for (int k = 0; k < 6; k++) failed |= !(ctx->half[k] = half_new(d));
    /* (a row of the six values with its border; a strip of the six sums; the windows' rows, a strip
     * each; then a row of the picture. The column windows' sums, and the rows' windows between strips.) */
    ctx->scratchRow = (size_t)6 * d->AW + (size_t)(6 + 2 * (2 * SLOTS_P + 4 * SLOTS_N)) * (STRIP + 16);
    ctx->scratchFloats = ctx->scratchRow + (size_t)3 * width;
    ctx->scratchSums = (size_t)12 * STRIP + (size_t)12 * (d->ah / BANDS + 2 * RP + 2);
    failed |= !scratch_for(ctx, threads_now());
    failed |= !(ctx->cntx = (float *)malloc((size_t)(width + 64) * sizeof(float)));
    if (failed) { vsdf_destroy(ctx); return NULL; }
    /* How many pixels of a kind lie within the limit test's reach along a row, inside the frame. */
    for (int x = 0; x < width + 64; x++) {   /* (and as far past the row's end as a vector reads) */
        const int lo = x - F_NYQ_RADIUS > (x & 1) ? x - F_NYQ_RADIUS : (x & 1), hi = x + F_NYQ_RADIUS < width - 1 ? x + F_NYQ_RADIUS : width - 1;
        ctx->cntx[x] = hi >= lo ? (float)((hi - lo) / 2 + 1) : 1.0f;
    }
    return ctx;
}

int vsdf_demosaic(const float *mosaic, int width, int height, const vsdf_params *params, float *rgb) {
    if (!vsdf_supported()) return VSDF_NO_VECTORS;
    if (width < 32 || height < 32) return VSDF_TOO_SMALL;
    vsdf_context *ctx = vsdf_create(width, height);
    if (!ctx) return VSDF_NO_MEMORY;
    const int result = vsdf_run(ctx, mosaic, params, rgb);
    vsdf_destroy(ctx);
    return result;
}

/* --- The passes, once per kind of vector -------------------------------------------------------- */

#define VSDF_CAT_(a, b) a##_##b
#define VSDF_CAT(a, b) VSDF_CAT_(a, b)
/* (a kind's names: vf is vf_sse41 in one and vf_avx2 in the other) */
#define vf VSDF_CAT(vf, VSDF_K)
#define vmask VSDF_CAT(vmask, VSDF_K)
#define v_set1 VSDF_CAT(v_set1, VSDF_K)
#define v_loadu VSDF_CAT(v_loadu, VSDF_K)
#define v_storeu VSDF_CAT(v_storeu, VSDF_K)
#define v_stream VSDF_CAT(v_stream, VSDF_K)
#define v_stream_end VSDF_CAT(v_stream_end, VSDF_K)
#define v_load2 VSDF_CAT(v_load2, VSDF_K)
#define v_add VSDF_CAT(v_add, VSDF_K)
#define v_sub VSDF_CAT(v_sub, VSDF_K)
#define v_mul VSDF_CAT(v_mul, VSDF_K)
#define v_div VSDF_CAT(v_div, VSDF_K)
#define v_min VSDF_CAT(v_min, VSDF_K)
#define v_max VSDF_CAT(v_max, VSDF_K)
#define v_sqrt VSDF_CAT(v_sqrt, VSDF_K)
#define v_abs VSDF_CAT(v_abs, VSDF_K)
#define v_gt VSDF_CAT(v_gt, VSDF_K)
#define v_lt VSDF_CAT(v_lt, VSDF_K)
#define v_sel VSDF_CAT(v_sel, VSDF_K)
#define v_add3 VSDF_CAT(v_add3, VSDF_K)
#define v_add4 VSDF_CAT(v_add4, VSDF_K)
#define v_clamp01 VSDF_CAT(v_clamp01, VSDF_K)
#define weight VSDF_CAT(weight, VSDF_K)
#define arm VSDF_CAT(arm, VSDF_K)
#define half_of VSDF_CAT(half_of, VSDF_K)
#define stream_copy VSDF_CAT(stream_copy, VSDF_K)

#if defined(VSDF_X86)
#define VSDF_KERNEL 1
#define VSDF_K sse41
#include __FILE__
#undef VSDF_KERNEL
#undef VSDF_K
#define VSDF_KERNEL 2
#define VSDF_K avx2
#include __FILE__
#elif defined(VSDF_NEON)
#define VSDF_KERNEL 3
#define VSDF_K neon
#include __FILE__
#else
#define VSDF_KERNEL 4
#define VSDF_K c
#include __FILE__
#endif

/* --- Which kind runs ------------------------------------------------------------------------------ */

#if defined(VSDF_X86)
static int chosen = -1;   /* 1 SSE4.1, 2 AVX2, 0 neither; -1 not asked yet */
static int kind(void) { if (chosen < 0) chosen = cpu_level(); return chosen; }
int vsdf_supported(void) { return cpu_level() >= 1; }
const char *vsdf_simd(void) { return kind() == 2 ? "AVX2" : "SSE4.1"; }
int vsdf_select(const char *simd) {
    const int have = cpu_level();
    int want = have;
    if (simd && !strcmp(simd, "SSE4.1")) want = 1;
    else if (simd && !strcmp(simd, "AVX2")) want = 2;
    else if (simd) return 0;
    if (want > have || want < 1) return 0;
    chosen = want;
    return 1;
}
int vsdf_run(vsdf_context *ctx, const float *mosaic, const vsdf_params *prm, float *rgb) {
    switch (kind()) {
        case 2: return vsdf_run_avx2(ctx, mosaic, prm, rgb);
        case 1: return vsdf_run_sse41(ctx, mosaic, prm, rgb);
        default: return VSDF_NO_VECTORS;
    }
}
#else
int vsdf_supported(void) { return 1; }   /* NEON is part of every 64-bit ARM; plain C runs anywhere */
#if defined(VSDF_NEON)
#define VSDF_ONLY "NEON"
#define vsdf_run_only vsdf_run_neon
#else
#define VSDF_ONLY "C"
#define vsdf_run_only vsdf_run_c
#endif
const char *vsdf_simd(void) { return VSDF_ONLY; }
int vsdf_select(const char *simd) { return !simd || !strcmp(simd, VSDF_ONLY); }
int vsdf_run(vsdf_context *ctx, const float *mosaic, const vsdf_params *prm, float *rgb) { return vsdf_run_only(ctx, mosaic, prm, rgb); }
#endif

#else   /* ====== a kind of vector: its functions, and the passes on them ================================ */

#undef VW
#if VSDF_KERNEL == 1

#if !defined(__SSE4_1__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse4.1"))), apply_to = function)
#define VSDF_TARGET_PUSHED 1
#elif !defined(__SSE4_1__) && defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("sse4.1")
#define VSDF_TARGET_PUSHED 2
#endif
#define VW 4
typedef __m128 vf;
typedef __m128 vmask;
static inline vf v_set1(float a) { return _mm_set1_ps(a); }
static inline vf v_loadu(const float *p) { return _mm_loadu_ps(p); }
static inline void v_storeu(float *p, vf a) { _mm_storeu_ps(p, a); }
/* (to a place a vector's size divides, past the caches: a plane's row that nothing reads again
 * before the pass is over need not be fetched to be overwritten) */
static inline void v_stream(float *p, vf a) { _mm_stream_ps(p, a); }
static inline void v_stream_end(void) { _mm_sfence(); }
/* p[0], p[2], p[4], p[6] */
static inline vf v_load2(const float *p) { return _mm_shuffle_ps(_mm_loadu_ps(p), _mm_loadu_ps(p + 4), _MM_SHUFFLE(2, 0, 2, 0)); }
static inline vf v_add(vf a, vf b) { return _mm_add_ps(a, b); }
static inline vf v_sub(vf a, vf b) { return _mm_sub_ps(a, b); }
static inline vf v_mul(vf a, vf b) { return _mm_mul_ps(a, b); }
static inline vf v_div(vf a, vf b) { return _mm_div_ps(a, b); }
static inline vf v_min(vf a, vf b) { return _mm_min_ps(a, b); }
static inline vf v_max(vf a, vf b) { return _mm_max_ps(a, b); }
static inline vf v_sqrt(vf a) { return _mm_sqrt_ps(a); }
static inline vf v_abs(vf a) { return _mm_andnot_ps(_mm_set1_ps(-0.0f), a); }
static inline vmask v_gt(vf a, vf b) { return _mm_cmpgt_ps(a, b); }
static inline vmask v_lt(vf a, vf b) { return _mm_cmplt_ps(a, b); }
/* where the mask holds: a, else b */
static inline vf v_sel(vmask m, vf a, vf b) { return _mm_blendv_ps(b, a, m); }

#elif VSDF_KERNEL == 2

#if !defined(__AVX2__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#define VSDF_TARGET_PUSHED 1
#elif !defined(__AVX2__) && defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2")
#define VSDF_TARGET_PUSHED 2
#endif
#define VW 8
typedef __m256 vf;
typedef __m256 vmask;
static inline vf v_set1(float a) { return _mm256_set1_ps(a); }
static inline vf v_loadu(const float *p) { return _mm256_loadu_ps(p); }
static inline void v_storeu(float *p, vf a) { _mm256_storeu_ps(p, a); }
/* (to a place a vector's size divides, past the caches: a plane's row that nothing reads again
 * before the pass is over need not be fetched to be overwritten) */
static inline void v_stream(float *p, vf a) { _mm256_stream_ps(p, a); }
static inline void v_stream_end(void) { _mm_sfence(); }
/* p[0], p[2], p[4], p[6] */
static inline vf v_load2(const float *p) {   /* (a shuffle stays within each half: the halves' middles swapped after it) */
    const __m256 s = _mm256_shuffle_ps(_mm256_loadu_ps(p), _mm256_loadu_ps(p + 8), _MM_SHUFFLE(2, 0, 2, 0));
    return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(s), _MM_SHUFFLE(3, 1, 2, 0)));
}
static inline vf v_add(vf a, vf b) { return _mm256_add_ps(a, b); }
static inline vf v_sub(vf a, vf b) { return _mm256_sub_ps(a, b); }
static inline vf v_mul(vf a, vf b) { return _mm256_mul_ps(a, b); }
static inline vf v_div(vf a, vf b) { return _mm256_div_ps(a, b); }
static inline vf v_min(vf a, vf b) { return _mm256_min_ps(a, b); }
static inline vf v_max(vf a, vf b) { return _mm256_max_ps(a, b); }
static inline vf v_sqrt(vf a) { return _mm256_sqrt_ps(a); }
static inline vf v_abs(vf a) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a); }
static inline vmask v_gt(vf a, vf b) { return _mm256_cmp_ps(a, b, _CMP_GT_OQ); }
static inline vmask v_lt(vf a, vf b) { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
/* where the mask holds: a, else b */
static inline vf v_sel(vmask m, vf a, vf b) { return _mm256_blendv_ps(b, a, m); }

#elif VSDF_KERNEL == 3

#define VW 4
typedef float32x4_t vf;
typedef uint32x4_t vmask;
static inline vf v_set1(float a) { return vdupq_n_f32(a); }
static inline vf v_loadu(const float *p) { return vld1q_f32(p); }
static inline void v_storeu(float *p, vf a) { vst1q_f32(p, a); }
static inline void v_stream(float *p, vf a) { vst1q_f32(p, a); }
static inline void v_stream_end(void) {}
static inline vf v_load2(const float *p) { return vld2q_f32(p).val[0]; }
static inline vf v_add(vf a, vf b) { return vaddq_f32(a, b); }
static inline vf v_sub(vf a, vf b) { return vsubq_f32(a, b); }
static inline vf v_mul(vf a, vf b) { return vmulq_f32(a, b); }
static inline vf v_div(vf a, vf b) { return vdivq_f32(a, b); }
static inline vf v_min(vf a, vf b) { return vminq_f32(a, b); }
static inline vf v_max(vf a, vf b) { return vmaxq_f32(a, b); }
static inline vf v_sqrt(vf a) { return vsqrtq_f32(a); }
static inline vf v_abs(vf a) { return vabsq_f32(a); }
static inline vmask v_gt(vf a, vf b) { return vcgtq_f32(a, b); }
static inline vmask v_lt(vf a, vf b) { return vcltq_f32(a, b); }
static inline vf v_sel(vmask m, vf a, vf b) { return vbslq_f32(m, a, b); }

#else

#define VW 1
typedef float vf;
typedef int vmask;
static inline vf v_set1(float a) { return a; }
static inline vf v_loadu(const float *p) { return p[0]; }
static inline void v_storeu(float *p, vf a) { p[0] = a; }
static inline void v_stream(float *p, vf a) { p[0] = a; }
static inline void v_stream_end(void) {}
static inline vf v_load2(const float *p) { return p[0]; }
static inline vf v_add(vf a, vf b) { return a + b; }
static inline vf v_sub(vf a, vf b) { return a - b; }
static inline vf v_mul(vf a, vf b) { return a * b; }
static inline vf v_div(vf a, vf b) { return a / b; }
static inline vf v_min(vf a, vf b) { return a < b ? a : b; }
static inline vf v_max(vf a, vf b) { return a > b ? a : b; }
static inline vf v_sqrt(vf a) { return sqrtf(a); }
static inline vf v_abs(vf a) { return fabsf(a); }
static inline vmask v_gt(vf a, vf b) { return a > b; }
static inline vmask v_lt(vf a, vf b) { return a < b; }
static inline vf v_sel(vmask m, vf a, vf b) { return m ? a : b; }

#endif

static inline vf v_add3(vf a, vf b, vf c) { return v_add(v_add(a, b), c); }
static inline vf v_add4(vf a, vf b, vf c, vf d) { return v_add(v_add(a, b), v_add(c, d)); }
static inline vf v_clamp01(vf a) { return v_min(v_max(a, v_set1(0.0f)), v_set1(1.0f)); }

/* --- The debayer --------------------------------------------------------------------------------- */

/* A candidate's weight before the gates: 1 / (scale x its roughness that isn't noise + ekSd)^2,
 * ekSd = ek x its own noise + eps; times the area's colour's say, 1 + prior / (1 + q^2), q how far
 * the candidate `c` is from the area's colour in tau (a tie-breaker: a candidate at it counts up to
 * 1 + prior times one far from it). Both as one quotient: a division is the costliest thing here. */
static inline vf weight(vf rough, vf nkNoise, vf ekSd, vf scale, vf c, vf area, vf invTau) {
    const vf a = v_add(v_mul(scale, v_max(v_sub(rough, nkNoise), v_set1(0.0f))), ekSd);
    const vf q = v_mul(v_sub(c, area), invTau), q2 = v_add(v_set1(1.0f), v_mul(q, q));
    return v_div(v_add(q2, v_set1(F_PRIOR)), v_mul(v_mul(a, a), q2));
}

/* An arm's mean estimate: its pixels at 0..4; beyond 1 only as far as its roughness is noise. */
static inline vf arm(vf d0, vf d1, vf d2, vf d3, vf d4, vf rough, float base) {
    vf decay = v_set1(F_DECAY), noisy = v_set1(0.0f);
    if (base > 0.0f) {
        const vf b2 = v_set1(base * base), picture = v_max(v_sub(rough, v_set1(base)), v_set1(0.0f));
        noisy = v_div(b2, v_add(b2, v_mul(picture, picture)));
        decay = v_add(decay, v_mul(v_set1(F_DECAY_NOISE - F_DECAY), noisy));
    }
    const vf w1 = decay, w2 = v_mul(v_mul(decay, decay), noisy), w3 = v_mul(w2, decay), w4 = v_mul(w3, decay);
    const vf top = v_add(v_add(d0, v_mul(w1, d1)), v_add3(v_mul(w2, d2), v_mul(w3, d3), v_mul(w4, d4)));
    return v_div(top, v_add(v_add(v_set1(1.0f), w1), v_add3(w2, w3, w4)));
}

static inline vf half_of(vf a, vf b) { return v_mul(v_set1(0.5f), v_add(a, b)); }

/* `n` floats copied past the caches (the picture's rows: made in a thread's scratch, where the
 * two kinds of pixel are written in turn, and sent out whole). */
static inline void stream_copy(float *dst, const float *src, size_t n) {
    size_t k = 0;
    while (k < n && ((uintptr_t)(dst + k) & (sizeof(vf) - 1))) { dst[k] = src[k]; k++; }
    for (; k + VW <= n; k += VW) v_stream(dst + k, v_loadu(src + k));
    for (; k < n; k++) dst[k] = src[k];
    v_stream_end();
}

/* A step between two neighbouring estimates along a line of `n` pixels is the one at `at` against
 * the next one, +1; seen from beyond the frame's edge, in the mirrored border, that is the one
 * before, -1. */
#define STEP_AT(at, n) ((at) < 0 || (at) > (n) - 1 ? -1 : 1)

static int VSDF_CAT(vsdf_run, VSDF_K)(vsdf_context *ctx, const float *mosaic, const vsdf_params *prm, float *rgb) {
    const dims *d = &ctx->d;
    const int w = d->w, h = d->h, W = d->W, AW = d->AW;
    int y;   /* (the rows' loops; declared here: Microsoft's OpenMP takes no declaration in a parallel loop's head) */
    const int cx = prm->cfa_x & 1, cy = prm->cfa_y & 1;

    /* The noise: m0, and a sample's variance in the root's domain per colour. */
    const int known = prm->noise_a > 0.0f;
    const float m0 = known && prm->noise_b / prm->noise_a > F_FLOOR ? prm->noise_b / prm->noise_a : F_FLOOR;
    float var[3];
    for (int c = 0; c < 3; c++) var[c] = known ? prm->noise_a * prm->wb[c] / 4.0f : 0.0f;
    /* ...and what it makes of each candidate and of its roughness, at a red [0] and a blue [1] pixel */
    line_gains gains;
    gains_of(&gains);
    const double meanAbs = sqrt(2.0 / 3.14159265358979323846);
    float base0[2], sdMid[2], noiseP[2], sdShort[2], noiseQ[2], sdLong[2];
    for (int k = 0; k < 2; k++) {
        const double vg = var[1], vc = var[k ? 2 : 0];
        base0[k] = (float)(meanAbs * sqrt(0.375 * (vg + vc)));
        sdMid[k] = (float)(0.8 * sqrt(vg / 2.0 + 0.375 * vc));
        noiseP[k] = (float)(meanAbs * sqrt(gains.pair[0] * vg + gains.pair[1] * vc));
        sdShort[k] = (float)sqrt(gains.shrt[0] * vg + gains.shrt[1] * vc);
        noiseQ[k] = (float)(meanAbs * sqrt(gains.longStep[0] * vg + gains.longStep[1] * vc));
        sdLong[k] = (float)sqrt(gains.lng[0] * vg + gains.lng[1] * vc);
    }

    TICK_START;
    /* The planes. T: the roots, and from fuGreen on green's root at every pixel (written in place:
     * only red and blue pixels change, and what is read of T beside them are green pixels). */
    float *pT = ctx->plane[0], *pDH = ctx->plane[1], *pDV = ctx->plane[2], *pTH = ctx->plane[3], *pTV = ctx->plane[4];
    float *pK = ctx->rb[0], *pZ = ctx->rb[1], *pGS = ctx->rb[2], *pKO = ctx->rb[3];
    const int CW = d->CW;
    float **half = ctx->half;
    if (!scratch_for(ctx, threads_now())) return VSDF_NO_MEMORY;
    float *T = origin(pT, d), *DH = origin(pDH, d), *DV = origin(pDV, d), *TH = origin(pTH, d), *TV = origin(pTV, d);
    float *K = rb_origin(pK, d), *Z = rb_origin(pZ, d), *GS = rb_origin(pGS, d), *KO = rb_origin(pKO, d);
    /* (Z, what green borrowed of its neighbours' detail, is for fuShrink alone) */
    const int shrinking = prm->shrink > 0.0f && known;

    /* --- fuDiff: the roots, then the 3-sample estimates ------------------------------------------ */
    #pragma omp parallel for schedule(static)
    for (y = 0; y < h; y++) {
        const float *m = mosaic + (size_t)y * w;
        float *t = T + (size_t)y * W;
        int x = 0;
        for (; x + VW <= w; x += VW) v_stream(t + x, v_sqrt(v_max(v_add(v_loadu(m + x), v_set1(m0)), v_set1(0.0f))));
        for (; x < w; x++) { const float v = m[x] + m0; t[x] = v > 0.0f ? sqrtf(v) : 0.0f; }   /* (the mosaic has no border) */
        v_stream_end();
    }
    mirror(pT, d);
    #pragma omp parallel for schedule(static)
    for (y = 0; y < h; y++) {
        const float *t = T + (size_t)y * W;
        float *dh = DH + (size_t)y * W, *dv = DV + (size_t)y * W;
        /* +1 at green pixels, -1 at red and blue ones, along the row */
        float sign[VW + 1];
        for (int k = 0; k <= VW; k++) sign[k] = ((k + cx + y + cy) & 1) ? 1.0f : -1.0f;
        for (int x = 0; x < w; x += VW) {
            const vf here = v_loadu(t + x), sg = v_loadu(sign + (x & 1));
            v_stream(dh + x, v_mul(sg, v_sub(here, half_of(v_loadu(t + x - 1), v_loadu(t + x + 1)))));
            v_stream(dv + x, v_mul(sg, v_sub(here, half_of(v_loadu(t + x - W), v_loadu(t + x + W)))));
        }
        v_stream_end();
    }
    mirror(pDH, d); mirror(pDV, d);

    TICK("fuDiff");
    /* --- fuRough ---------------------------------------------------------------------------------- */
    #pragma omp parallel for schedule(static)
    for (y = 0; y < h; y++) {
        const float *dh = DH + (size_t)y * W, *dv = DV + (size_t)y * W;
        float *th = TH + (size_t)y * W, *tv = TV + (size_t)y * W;
        for (int x = 0; x < w; x += VW) {
            vf a = v_set1(0.0f), b = v_set1(0.0f);
            for (int k = -2; k <= 2; k++) {
                a = v_add(a, v_mul(v_set1(0.5f), v_abs(v_sub(v_loadu(dh + x - 2 + (ptrdiff_t)k * W), v_loadu(dh + x + 2 + (ptrdiff_t)k * W)))));
                b = v_add(b, v_mul(v_set1(0.5f), v_abs(v_sub(v_loadu(dv + x + k - 2 * W), v_loadu(dv + x + k + 2 * W)))));
            }
            v_stream(th + x, a);
            v_stream(tv + x, b);
        }
        v_stream_end();
    }
    mirror(pTH, d); mirror(pTV, d);

    TICK("fuRough");
    /* --- fuArea, fuAreaSum: a block's upper and lower red or blue pixel ---------------------------
     * Six values of each: the area's colour x its weight, the weight, and the limit test's four (the
     * row's long estimate, its square, the column's, its square), each summed over the blocks
     * around ([0] and [1] within RP, the four within RN). Kept of them, in half[0..2] for the upper
     * pixel and half[3..5] for the lower: the area's colour, and how false the row's and the
     * column's side are at the sensor's limit. */
    {
        const int aw = d->aw, ah = d->ah, SB = STRIP + 16;   /* (a strip's row in the scratch, and a vector's end) */
        int band;
        #pragma omp parallel for schedule(static)
        for (band = 0; band < BANDS; band++) {
            const int y0 = (int)((long long)ah * band / BANDS), y1 = (int)((long long)ah * (band + 1) / BANDS);
            if (y1 <= y0) continue;
            float *scratch = ctx->scratch + (size_t)thread_here() * ctx->scratchFloats;
            double *sums = ctx->sums + (size_t)thread_here() * ctx->scratchSums;
            double *along = sums + (size_t)12 * STRIP;   /* the rows' windows: [row of the band][upper or lower][value] */
            float *raw[6], *summed[6];
            memset(scratch, 0, (size_t)6 * AW * sizeof(float));
            for (int k = 0; k < 6; k++) { raw[k] = scratch + (size_t)k * AW + HP; summed[k] = scratch + (size_t)6 * AW + (size_t)k * SB; }
            /* (the column windows' rows: [upper or lower pixel][value][slot], a strip each) */
            float *ringP = scratch + (size_t)6 * AW + (size_t)6 * SB, *ringN = ringP + (size_t)2 * 2 * SLOTS_P * SB;
            for (int b0 = 0; b0 < aw; b0 += STRIP) {
                const int b1 = b0 + STRIP < aw ? b0 + STRIP : aw, bw = b1 - b0;
                /* A row of blocks comes in RP rows ahead of the one whose sums it completes. */
                for (int row = y0 - RP; row <= y1 - 1 + RP; row++) {
                    const int stepP = row - (y0 - RP), stepN = row - (y0 - RN), forN = stepN >= 0 && row <= y1 - 1 + RN;
                    for (int lower = 0; lower < 2; lower++) {
                        const int yy = 2 * row + lower;
                        float *slotP = ringP + ((size_t)(lower * 2) * SLOTS_P + (size_t)(stepP % SLOTS_P)) * SB;   /* [1]: + SLOTS_P rows */
                        float *slotN = ringN + ((size_t)(lower * 4) * SLOTS_N + (size_t)((forN ? stepN : 0) % SLOTS_N)) * SB;
                        if (row >= 0 && row < ah && yy < h) {
                            const int off = ((yy + cy) ^ cx) & 1;   /* the row's first red or blue pixel */
                            const float *dh = DH + (size_t)yy * W, *dv = DV + (size_t)yy * W;
                            /* (the six values of the strip's blocks and of those its windows reach) */
                            const int have = (w - off + 1) >> 1, from = b0 - RP - 1 > 0 ? b0 - RP - 1 : 0, upTo = b1 + RP < have ? b1 + RP : have;
                            int i = from;
                            for (int x = off + 2 * from; i < upTo; x += 2 * VW, i += VW) {
                                const vf h1 = v_load2(dh + x - 1), h2 = v_load2(dh + x + 1), v1 = v_load2(dv + x - W), v2 = v_load2(dv + x + W);
                                const vf mh = half_of(h1, h2), mv = half_of(v1, v2), diff = v_sub(mh, mv);
                                const vf a = v_div(v_set1(1.0f), v_add(v_set1(F_PRIOR_EPS * F_PRIOR_EPS), v_mul(diff, diff)));
                                v_storeu(raw[0] + i, v_mul(a, half_of(mh, mv)));
                                v_storeu(raw[1] + i, a);
                                if (forN) {
                                    const vf lh = v_mul(v_set1(0.125f), v_add3(v_load2(dh + x - 2), v_mul(v_set1(2.0f), v_add3(h1, v_load2(dh + x), h2)), v_load2(dh + x + 2)));
                                    const vf lv = v_mul(v_set1(0.125f), v_add3(v_load2(dv + x - 2 * W), v_mul(v_set1(2.0f), v_add3(v1, v_load2(dv + x), v2)), v_load2(dv + x + 2 * W)));
                                    v_storeu(raw[2] + i, lh); v_storeu(raw[3] + i, v_mul(lh, lh));
                                    v_storeu(raw[4] + i, lv); v_storeu(raw[5] + i, v_mul(lv, lv));
                                }
                            }
                            /* (what a vector wrote past the row's last such pixel: the border's zeros
                             * again; so is a last block whose pixel lies beyond an odd frame's last column) */
                            for (int k = 0; k < 6; k++) for (int j = have; j < aw + HP && j < b1 + RP + VW; j++) raw[k][j] = 0.0f;
                            double *state = along + (size_t)(stepP * 2 + lower) * 6;
                            sum_along(raw[0], raw[1], slotP, slotP + (size_t)SLOTS_P * SB, b0, b1, RP, state);
                            if (forN) {
                                sum_along(raw[2], raw[3], slotN, slotN + (size_t)SLOTS_N * SB, b0, b1, RN, state + 2);
                                sum_along(raw[4], raw[5], slotN + (size_t)2 * SLOTS_N * SB, slotN + (size_t)3 * SLOTS_N * SB, b0, b1, RN, state + 4);
                            }
                        } else {   /* (a row of blocks beyond the picture, or an odd frame's missing last row: left out) */
                            for (int k = 0; k < 2; k++) memset(slotP + (size_t)k * SLOTS_P * SB, 0, (size_t)bw * sizeof(float));
                            if (forN) for (int k = 0; k < 4; k++) memset(slotN + (size_t)k * SLOTS_N * SB, 0, (size_t)bw * sizeof(float));
                        }
                        /* The column windows: the sums of the row this one completes. */
                        if (stepP >= 2 * RP) {
                            const int to = row - RP;
                            for (int k = 0; k < 2; k++) {
                                const float *ring = ringP + (size_t)(lower * 2 + k) * SLOTS_P * SB;
                                double *sum = sums + (size_t)(lower * 6 + k) * STRIP;
                                if (to == y0) sum_down_first(sum, ring, 2 * RP + 1, SB, bw, summed[k]);
                                else sum_down_step(sum, ring + (size_t)(stepP % SLOTS_P) * SB, ring + (size_t)((stepP - 2 * RP - 1) % SLOTS_P) * SB, bw, summed[k]);
                            }
                            float *out = half_origin(half[lower * 3], d) + (size_t)to * AW + b0;
                            for (int i = 0; i < bw; i += VW) {
                                const vf weight = v_loadu(summed[1] + i);
                                v_stream(out + i, v_sel(v_gt(weight, v_set1(0.0f)), v_div(v_loadu(summed[0] + i), weight), v_set1(0.0f)));
                            }
                            v_stream_end();
                        }
                        if (forN && stepN >= 2 * RN) {
                            const int to = row - RN;
                            for (int k = 0; k < 4; k++) {
                                const float *ring = ringN + (size_t)(lower * 4 + k) * SLOTS_N * SB;
                                double *sum = sums + (size_t)(lower * 6 + 2 + k) * STRIP;
                                if (to == y0) sum_down_first(sum, ring, 2 * RN + 1, SB, bw, summed[2 + k]);
                                else sum_down_step(sum, ring + (size_t)(stepN % SLOTS_N) * SB, ring + (size_t)((stepN - 2 * RN - 1) % SLOTS_N) * SB, bw, summed[2 + k]);
                            }
                            /* At the sensor's limit: the variances of the row's and the column's long
                             * estimates over the pixels of this kind around; a side whose variance is
                             * far above the other's is the false one. */
                            const int py = 2 * to + lower, off = ((py + cy) ^ cx) & 1;
                            const int ylo = py - F_NYQ_RADIUS > (py & 1) ? py - F_NYQ_RADIUS : (py & 1), yhi = py + F_NYQ_RADIUS < h - 1 ? py + F_NYQ_RADIUS : h - 1;
                            const vf cnty = v_set1((float)((yhi - ylo) / 2 + 1)), zero = v_set1(0.0f), one = v_set1(1.0f);
                            const vf e2 = v_set1(F_NYQ_EPS * F_NYQ_EPS);
                            float *outH = half_origin(half[lower * 3 + 1], d) + (size_t)to * AW + b0, *outV = half_origin(half[lower * 3 + 2], d) + (size_t)to * AW + b0;
                            for (int i = 0; i < bw; i += VW) {
                                const vf count = v_mul(v_load2(ctx->cntx + off + 2 * (b0 + i)), cnty);
                                const vf lx = v_div(v_loadu(summed[2] + i), count), ly = v_div(v_loadu(summed[3] + i), count);
                                const vf lz = v_div(v_loadu(summed[4] + i), count), lw = v_div(v_loadu(summed[5] + i), count);
                                const vf varH = v_add(v_max(v_sub(ly, v_mul(lx, lx)), zero), e2), varV = v_add(v_max(v_sub(lw, v_mul(lz, lz)), zero), e2);
                                const vf rh = v_div(v_mul(v_set1(F_NYQ_TAU), varV), varH), rv = v_div(v_mul(v_set1(F_NYQ_TAU), varH), varV);
                                const vmask many = v_gt(count, one);
                                v_stream(outH + i, v_sel(many, v_sel(v_lt(rh, one), v_sub(one, v_mul(rh, rh)), zero), zero));
                                v_stream(outV + i, v_sel(many, v_sel(v_lt(rv, one), v_sub(one, v_mul(rv, rv)), zero), zero));
                            }
                            v_stream_end();
                        }
                    }
                }
            }
        }
    }

    TICK("fuArea");
    /* --- fuGreen ---------------------------------------------------------------------------------- */
    #pragma omp parallel for schedule(static)
    for (y = 0; y < h; y++) {
        const int off = ((y + cy) ^ cx) & 1, blue = (y + cy) & 1, up = !(y & 1);
        const float *dh = DH + (size_t)y * W, *dv = DV + (size_t)y * W, *th = TH + (size_t)y * W, *tv = TV + (size_t)y * W;
        float *t = T + (size_t)y * W, *kk = K + (size_t)y * CW, *zz = Z + (size_t)y * CW, *gs = GS + (size_t)y * CW;
        const float *area[3];
        for (int k = 0; k < 3; k++) area[k] = half_origin(half[(up ? 0 : 3) + k], d) + (size_t)(y >> 1) * AW;
        const float b0 = base0[blue];
        const vf zero = v_set1(0.0f), one = v_set1(1.0f), eps = v_set1(F_EPS);
        const vf nkArm = v_set1(F_NK * b0), ekArm = v_set1(F_EK * sdMid[blue] + F_EPS);
        const vf nkShort = v_set1(F_NK * noiseP[blue]), ekShort = v_set1(F_EK * sdShort[blue] + F_EPS);
        const vf nkLong = v_set1(F_NK * noiseQ[blue]), ekLong = v_set1(F_EK * sdLong[blue] + F_EPS);
        const vf over = v_set1(F_GATE_NOISE * b0), fifth = v_set1(0.2f), twentieth = v_set1(0.05f);
        const vf two = v_set1(2.0f), eighth = v_set1(0.125f), third = v_set1(1.0f / 3.0f), longScale = v_set1(F_LONG_SCALE);
        /* The one-sided candidates' roughness is of steps between neighbouring estimates: the one
         * at a place and the next (STEP_AT). Above and below, which of vv[] the next is: */
        const int n2 = 3 + STEP_AT(y - 2, h), n3 = 2 + STEP_AT(y - 3, h), s1 = 6 + STEP_AT(y + 1, h), s2 = 7 + STEP_AT(y + 2, h);
        int i = 0;
        for (int x = off; x < w; x += 2 * VW, i += VW) {
            /* The 3-sample estimates along the row (hh) and the column (vv), 5 to each side ([5]: here). */
            vf hh[11], vv[11];
            for (int k = 0; k < 11; k++) {
                hh[k] = v_load2(dh + x + k - 5);
                vv[k] = v_load2(dv + x + (ptrdiff_t)(k - 5) * W);
            }
            const vf th0 = v_load2(th + x), tv0 = v_load2(tv + x);

            /* The four arms. */
            const vf rW = v_mul(twentieth, v_add4(th0, v_load2(th + x - 1), v_load2(th + x - 2), v_load2(th + x - 3)));
            const vf rE = v_mul(twentieth, v_add4(th0, v_load2(th + x + 1), v_load2(th + x + 2), v_load2(th + x + 3)));
            const vf rN = v_mul(twentieth, v_add4(tv0, v_load2(tv + x - W), v_load2(tv + x - 2 * W), v_load2(tv + x - 3 * W)));
            const vf rS = v_mul(twentieth, v_add4(tv0, v_load2(tv + x + W), v_load2(tv + x + 2 * W), v_load2(tv + x + 3 * W)));
            const vf mh0 = half_of(hh[4], hh[6]), mv0 = half_of(vv[4], vv[6]);
            const vf bW = arm(mh0, half_of(hh[3], hh[5]), half_of(hh[2], hh[4]), half_of(hh[1], hh[3]), half_of(hh[0], hh[2]), rW, b0);
            const vf bE = arm(mh0, half_of(hh[5], hh[7]), half_of(hh[6], hh[8]), half_of(hh[7], hh[9]), half_of(hh[8], hh[10]), rE, b0);
            const vf bN = arm(mv0, half_of(vv[3], vv[5]), half_of(vv[2], vv[4]), half_of(vv[1], vv[3]), half_of(vv[0], vv[2]), rN, b0);
            const vf bS = arm(mv0, half_of(vv[5], vv[7]), half_of(vv[6], vv[8]), half_of(vv[7], vv[9]), half_of(vv[8], vv[10]), rS, b0);
            /* (the area's colour, which every candidate's weight takes in: weight()) */
            const vf spread = v_sub(v_max(v_max(bW, bE), v_max(bN, bS)), v_min(v_min(bW, bE), v_min(bN, bS)));
            const vf ar = v_loadu(area[0] + i);
            const vf invTau = v_div(one, v_add(v_mul(v_set1(F_PRIOR_TAU), spread), eps));
            vf xW = weight(rW, nkArm, ekArm, one, bW, ar, invTau), xE = weight(rE, nkArm, ekArm, one, bE, ar, invTau);
            vf xN = weight(rN, nkArm, ekArm, one, bN, ar, invTau), xS = weight(rS, nkArm, ekArm, one, bS, ar, invTau);

            /* The four one-sided candidates. */
            const vf cW = hh[4], cE = hh[6], cN = vv[4], cS = vv[6];
            vf sW, sE;
            if (x >= 3 && x + 2 * VW <= w - 1) {
                sW = half_of(v_abs(v_sub(hh[3], hh[4])), v_abs(v_sub(hh[2], hh[3])));
                sE = half_of(v_abs(v_sub(hh[6], hh[7])), v_abs(v_sub(hh[7], hh[8])));
            } else {   /* (at the row's ends, where the next is the one before) */
                float a[4][VW];
                for (int j = 0; j < VW; j++) {
                    const float *c = dh + x + 2 * j;
                    const int xj = x + 2 * j;
                    a[0][j] = fabsf(c[-2] - c[-2 + STEP_AT(xj - 2, w)]); a[1][j] = fabsf(c[-3] - c[-3 + STEP_AT(xj - 3, w)]);
                    a[2][j] = fabsf(c[1] - c[1 + STEP_AT(xj + 1, w)]); a[3][j] = fabsf(c[2] - c[2 + STEP_AT(xj + 2, w)]);
                }
                sW = half_of(v_loadu(a[0]), v_loadu(a[1]));
                sE = half_of(v_loadu(a[2]), v_loadu(a[3]));
            }
            const vf sN = half_of(v_abs(v_sub(vv[3], vv[n2])), v_abs(v_sub(vv[2], vv[n3])));
            const vf sS = half_of(v_abs(v_sub(vv[6], vv[s1])), v_abs(v_sub(vv[7], vv[s2])));
            vf wW = weight(sW, nkShort, ekShort, one, cW, ar, invTau), wE = weight(sE, nkShort, ekShort, one, cE, ar, invTau);
            vf wN = weight(sN, nkShort, ekShort, one, cN, ar, invTau), wS = weight(sS, nkShort, ekShort, one, cS, ar, invTau);

            /* The two long candidates: 5 estimates weighed 1 2 2 2 1. */
            vf lh[5], lv[5];
            for (int j = 0; j < 5; j++) {
                lh[j] = v_mul(eighth, v_add3(hh[j + 1], v_mul(two, v_add3(hh[j + 2], hh[j + 3], hh[j + 4])), hh[j + 5]));
                lv[j] = v_mul(eighth, v_add3(vv[j + 1], v_mul(two, v_add3(vv[j + 2], vv[j + 3], vv[j + 4])), vv[j + 5]));
            }
            const vf lH = v_mul(third, v_add3(v_abs(v_sub(lh[0], lh[2])), v_abs(v_sub(lh[1], lh[3])), v_abs(v_sub(lh[2], lh[4]))));
            const vf lV = v_mul(third, v_add3(v_abs(v_sub(lv[0], lv[2])), v_abs(v_sub(lv[1], lv[3])), v_abs(v_sub(lv[2], lv[4]))));
            vf wH = weight(lH, nkLong, ekLong, longScale, lh[2], ar, invTau), wV = weight(lV, nkLong, ekLong, longScale, lv[2], ar, invTau);

            /* The gates. */
            const vf bestArm = v_min(v_max(v_sub(v_mul(th0, fifth), over), zero), v_max(v_sub(v_mul(tv0, fifth), over), zero));
            const vf bestShort = v_min(v_min(v_max(v_sub(sW, nkShort), zero), v_max(v_sub(sE, nkShort), zero)),
                                       v_min(v_max(v_sub(sN, nkShort), zero), v_max(v_sub(sS, nkShort), zero)));
            const vf gS = v_sel(v_gt(bestArm, eps), v_clamp01(v_div(v_sub(bestArm, v_mul(v_set1(F_GATE_SHORT), bestShort)), bestArm)), zero);
            const vf gL = v_clamp01(v_sub(one, v_div(v_mul(v_set1(F_GATE_LONG), v_abs(v_sub(lh[2], lv[2]))), v_add(spread, eps))));
            const vf arms = v_sub(one, gL);
            wW = v_mul(wW, gS); wE = v_mul(wE, gS); wN = v_mul(wN, gS); wS = v_mul(wS, gS);
            wH = v_mul(wH, gL); wV = v_mul(wV, gL);
            xW = v_mul(xW, arms); xE = v_mul(xE, arms); xN = v_mul(xN, arms); xS = v_mul(xS, arms);

            /* At the sensor's limit: as far as a side is the false one (fuArea), it has no say. */
            const vf falseH = v_loadu(area[1] + i), falseV = v_loadu(area[2] + i);
            const vf kH = v_sub(one, falseH), kV = v_sub(one, falseV);
            wW = v_mul(wW, kH); wE = v_mul(wE, kH); wH = v_mul(wH, kH); xW = v_mul(xW, kH); xE = v_mul(xE, kH);
            wN = v_mul(wN, kV); wS = v_mul(wS, kV); wV = v_mul(wV, kV); xN = v_mul(xN, kV); xS = v_mul(xS, kV);

            /* The ten fused. */
            const vf sum = v_add(v_add(v_add4(wW, wE, wN, wS), v_add(wH, wV)), v_add(v_add4(xW, xE, xN, xS), v_set1(1e-30f)));
            vf dd = v_div(v_add(v_add(v_add4(v_mul(wW, cW), v_mul(wE, cE), v_mul(wN, cN), v_mul(wS, cS)), v_add(v_mul(wH, lh[2]), v_mul(wV, lv[2]))),
                                v_add4(v_mul(xW, bW), v_mul(xE, bE), v_mul(xN, bN), v_mul(xS, bS))), sum);
            /* (As far as one side is the false one, the answer is the other side's limit estimate:
             * its line's estimates weighed 1 2 3 4 5 4 3 2 1. With neither false this changes nothing.) */
            const vf nh = v_mul(v_set1(0.04f), v_add(v_add4(v_mul(v_set1(5.0f), hh[5]), v_mul(v_set1(4.0f), v_add(hh[4], hh[6])),
                                                           v_mul(v_set1(3.0f), v_add(hh[3], hh[7])), v_mul(two, v_add(hh[2], hh[8]))), v_add(hh[1], hh[9])));
            const vf nv = v_mul(v_set1(0.04f), v_add(v_add4(v_mul(v_set1(5.0f), vv[5]), v_mul(v_set1(4.0f), v_add(vv[4], vv[6])),
                                                           v_mul(v_set1(3.0f), v_add(vv[3], vv[7])), v_mul(two, v_add(vv[2], vv[8]))), v_add(vv[1], vv[9])));
            const vf fused = v_sub(v_sub(one, falseH), falseV);
            dd = v_add3(v_mul(fused, dd), v_mul(falseV, nh), v_mul(falseH, nv));

            const vf green = v_add(v_load2(t + x), dd);
            if (shrinking) {   /* green less the mean of its neighbours as the candidates weighed them */
                const vf tl = v_load2(t + x - 1), tr = v_load2(t + x + 1), tu = v_load2(t + x - W), td = v_load2(t + x + W);
                const vf halfH = v_mul(v_set1(0.5f), wH), halfV = v_mul(v_set1(0.5f), wV);
                vf beside = v_div(v_add4(v_mul(v_add3(wW, xW, halfH), tl), v_mul(v_add3(wE, xE, halfH), tr),
                                         v_mul(v_add3(wN, xN, halfV), tu), v_mul(v_add3(wS, xS, halfV), td)), sum);
                beside = v_add3(v_mul(fused, beside), v_mul(falseV, half_of(tl, tr)), v_mul(falseH, half_of(tu, td)));
                v_stream(zz + i, v_sub(green, beside));
            }
            v_stream(kk + i, dd);
            v_stream(gs + i, gS);
            float og[VW];
            v_storeu(og, green);
            for (int j = 0; j < VW && x + 2 * j < w; j++) t[x + 2 * j] = og[j];
        }
        v_stream_end();
    }

    TICK("fuGreen");
    /* --- fuShrink: the borrowed detail weighed against its noise ---------------------------------- */
    if (shrinking) {
        rb_mirror(pZ, d, cx, cy);
        #pragma omp parallel for schedule(static)
        for (y = 0; y < h; y++) {
            const int off = ((y + cy) ^ cx) & 1, blue = (y + cy) & 1;
            const float *zz = Z + (size_t)y * CW;
            float *t = T + (size_t)y * W, *kk = K + (size_t)y * CW;
            const vf expected = v_set1(prm->shrink * (0.3f * var[blue ? 2 : 0] + 0.1f * var[1])), zero = v_set1(0.0f), one = v_set1(1.0f);
            int i = 0;
            for (int x = off; x < w; x += 2 * VW, i += VW) {
                vf mean = zero;
                for (int b = -1; b <= 1; b++) {
                    for (int a = -1; a <= 1; a++) {
                        const vf v = v_loadu(zz + i + a + (ptrdiff_t)(2 * b) * CW);
                        mean = v_add(mean, v_mul(v, v));
                    }
                }
                mean = v_mul(mean, v_set1(1.0f / 9.0f));
                const vf keep = v_sel(v_gt(mean, zero), v_div(v_max(v_sub(mean, expected), zero), mean), one);
                const vf lessOf = v_mul(v_sub(one, keep), v_loadu(zz + i));
                float less[VW];
                v_storeu(less, lessOf);
                v_storeu(kk + i, v_sub(v_loadu(kk + i), lessOf));
                for (int j = 0; j < VW && x + 2 * j < w; j++) t[x + 2 * j] -= less[j];
            }
        }
    }
    mirror(pT, d); rb_mirror(pK, d, cx, cy); rb_mirror(pGS, d, cx, cy);

    TICK("fuShrink");
    /* --- fuRb: red at blue and blue at red (green minus the other colour) ------------------------
     * The pixel's diagonal neighbours are the rows above and below, whose first red or blue pixel
     * is at the other place: the one at x - 1 is their [i + off - 1], the one at x + 1 their [i + off]. */
    #pragma omp parallel for schedule(static)
    for (y = 0; y < h; y++) {
        const int off = ((y + cy) ^ cx) & 1;
        const float *t = T + (size_t)y * W;
        const float *ku = K + (ptrdiff_t)(y - 1) * CW + off, *kd = K + (ptrdiff_t)(y + 1) * CW + off;
        const float *ku3 = K + (ptrdiff_t)(y - 3) * CW + off, *kd3 = K + (ptrdiff_t)(y + 3) * CW + off;
        const float *gs = GS + (size_t)y * CW, *gu = GS + (ptrdiff_t)(y - 1) * CW + off, *gd = GS + (ptrdiff_t)(y + 1) * CW + off;
        float *ko = KO + (size_t)y * CW;
        const vf eps = v_set1(F_EPS), one = v_set1(1.0f);
        int i = 0;
        for (int x = off; x < w; x += 2 * VW, i += VW) {
            const vf g = v_load2(t + x);
            const vf ka = v_loadu(ku + i - 1), kb = v_loadu(ku + i), kc = v_loadu(kd + i - 1), kd4 = v_loadu(kd + i);
            const vf beyond = v_add(v_add4(v_loadu(ku3 + i - 1), v_loadu(ku3 + i), v_loadu(ku + i - 2), v_loadu(ku + i + 1)),
                                    v_add4(v_loadu(kd + i - 2), v_loadu(kd + i + 1), v_loadu(kd3 + i - 1), v_loadu(kd3 + i)));
            const vf wide = v_mul(v_set1(1.0f / 32.0f), v_sub(v_mul(v_set1(10.0f), v_add4(ka, kb, kc, kd4)), beyond));
            /* in narrow hard structure: the four nearest, each by how little green changes towards it */
            const vf hard = v_max(v_loadu(gs + i), v_max(v_max(v_loadu(gu + i - 1), v_loadu(gu + i)), v_max(v_loadu(gd + i - 1), v_loadu(gd + i))));
            const vf wa = v_div(one, v_add3(eps, v_abs(v_sub(g, v_load2(t + x - W - 1))), v_abs(v_sub(g, v_load2(t + x - 2 * W - 2)))));
            const vf wb = v_div(one, v_add3(eps, v_abs(v_sub(g, v_load2(t + x - W + 1))), v_abs(v_sub(g, v_load2(t + x - 2 * W + 2)))));
            const vf wc = v_div(one, v_add3(eps, v_abs(v_sub(g, v_load2(t + x + W - 1))), v_abs(v_sub(g, v_load2(t + x + 2 * W - 2)))));
            const vf wd = v_div(one, v_add3(eps, v_abs(v_sub(g, v_load2(t + x + W + 1))), v_abs(v_sub(g, v_load2(t + x + 2 * W + 2)))));
            const vf near4 = v_div(v_add4(v_mul(wa, ka), v_mul(wb, kb), v_mul(wc, kc), v_mul(wd, kd4)), v_add4(wa, wb, wc, wd));
            v_stream(ko + i, v_add(v_mul(wide, v_sub(one, hard)), v_mul(near4, hard)));
        }
        v_stream_end();
    }
    rb_mirror(pKO, d, cx, cy);

    TICK("fuRb");
    /* --- fuFinal: red and blue at green, and out of the square root ------------------------------- */
    #pragma omp parallel for schedule(static)
    for (y = 0; y < h; y++) {
        const int off = ((y + cy) ^ cx) & 1, blue = (y + cy) & 1;
        const float *t = T + (size_t)y * W, *m = mosaic + (size_t)y * w;
        /* (at a green pixel, the row's j-th: the red or blue pixel left of it is the row's [j - off],
         * the one above it the row above's [j]) */
        const float *kk = K + (size_t)y * CW, *ko = KO + (size_t)y * CW, *kl = kk - off, *kol = ko - off;
        const float *kU = K + (ptrdiff_t)(y - 1) * CW, *kD = K + (ptrdiff_t)(y + 1) * CW, *koU = KO + (ptrdiff_t)(y - 1) * CW, *koD = KO + (ptrdiff_t)(y + 1) * CW;
        float *o = ctx->scratch + (size_t)thread_here() * ctx->scratchFloats + ctx->scratchRow;
        const vf eps = v_set1(F_EPS), one = v_set1(1.0f), zero = v_set1(0.0f), vm0 = v_set1(m0), vg = v_set1(var[1]);
        /* Out of the root. A red or blue made here lost its noise less green's to the mean of noisy
         * roots: put back, by the value's level (vsdf.js: lost). [0] red, [1] blue. */
        const vf vc[2] = { v_set1(var[0]), v_set1(var[2]) }, wm[2] = { v_set1(prm->wb[0] * m0), v_set1(prm->wb[2] * m0) };
        #define MADE(root, c) do { const vf v_ = v_sub(v_mul(root, root), vm0), x_ = v_max(v_, zero); \
            made = v_sub(v_add(v_, v_div(v_mul(vc[c], v_add(x_, wm[c])), v_add(x_, vm0))), vg); } while (0)
        /* at red and blue pixels: green, and the other colour */
        for (int x = off, i = 0; x < w; x += 2 * VW, i += VW) {
            const vf g = v_load2(t + x);
            vf made;
            MADE(v_sub(g, v_loadu(ko + i)), blue ? 0 : 1);
            float og[VW], oo[VW];
            v_storeu(og, v_sub(v_mul(g, g), vm0)); v_storeu(oo, made);
            for (int j = 0; j < VW && x + 2 * j < w; j++) {
                const int xj = x + 2 * j;
                float *p = o + (size_t)xj * 3;
                p[1] = og[j];
                if (blue) { p[0] = oo[j]; p[2] = m[xj]; } else { p[0] = m[xj]; p[2] = oo[j]; }
            }
        }
        /* at green pixels: red and blue from the four neighbours' differences, each by how little
         * green changes towards it. Left and right hold the row's colour as measured (K) and the other
         * as made (KO); above and below the other way round. */
        for (int x = 1 - off, j0 = 0; x < w; x += 2 * VW, j0 += VW) {
            const vf g = v_load2(t + x);
            vf wl = v_div(one, v_add3(eps, v_abs(v_sub(g, v_load2(t + x - 1))), v_abs(v_sub(g, v_load2(t + x - 2)))));
            vf wr = v_div(one, v_add3(eps, v_abs(v_sub(g, v_load2(t + x + 1))), v_abs(v_sub(g, v_load2(t + x + 2)))));
            vf wu = v_div(one, v_add3(eps, v_abs(v_sub(g, v_load2(t + x - W))), v_abs(v_sub(g, v_load2(t + x - 2 * W)))));
            vf wd = v_div(one, v_add3(eps, v_abs(v_sub(g, v_load2(t + x + W))), v_abs(v_sub(g, v_load2(t + x + 2 * W)))));
            const vf sum = v_add4(wl, wr, wu, wd);
            wl = v_div(wl, sum); wr = v_div(wr, sum); wu = v_div(wu, sum); wd = v_div(wd, sum);
            const vf rowOwn = v_sub(g, v_add4(v_mul(wl, v_loadu(kl + j0)), v_mul(wr, v_loadu(kl + j0 + 1)), v_mul(wu, v_loadu(koU + j0)), v_mul(wd, v_loadu(koD + j0))));
            const vf rowOther = v_sub(g, v_add4(v_mul(wl, v_loadu(kol + j0)), v_mul(wr, v_loadu(kol + j0 + 1)), v_mul(wu, v_loadu(kU + j0)), v_mul(wd, v_loadu(kD + j0))));
            vf made;
            float red[VW], blu[VW];
            MADE(blue ? rowOther : rowOwn, 0); v_storeu(red, made);
            MADE(blue ? rowOwn : rowOther, 1); v_storeu(blu, made);
            for (int j = 0; j < VW && x + 2 * j < w; j++) {
                const int xj = x + 2 * j;
                float *p = o + (size_t)xj * 3;
                p[0] = red[j]; p[1] = m[xj]; p[2] = blu[j];
            }
        }
        #undef MADE
        stream_copy(rgb + (size_t)y * w * 3, o, (size_t)w * 3);
    }

    TICK("fuFinal");
    return VSDF_OK;
}

#if defined(VSDF_TARGET_PUSHED) && VSDF_TARGET_PUSHED == 1
#pragma clang attribute pop
#elif defined(VSDF_TARGET_PUSHED) && VSDF_TARGET_PUSHED == 2
#pragma GCC pop_options
#endif
#undef VSDF_TARGET_PUSHED

#endif   /* ====== VSDF_KERNEL ========================================================================= */
