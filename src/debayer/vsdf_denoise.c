/* VSDF's two denoisers and its noise, in C (vsdf_denoise.h). Each function follows its JavaScript in
 * debayerlab step for step (web/lib/denoise.js, web/lib/chroma.js, web/lib/noise-model.js,
 * tools/noise.js), in 32-bit floats as vsdf.c; rows in parallel where compiled with OpenMP. */
#include "vsdf_denoise.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define VSDF_FLOOR 0.002f   /* the smallest offset under the root: as VSDF's (m_min) */

/* A place mirrored into 0..n-1 (as denoise.js's mx applied twice, chroma.js's ix): what lies a step
 * past an edge is what lies a step inside it. Clamped last, for planes smaller than a step. */
static inline int mirror(int x, int n)
{
    if (n <= 1) return 0;
    if (x < 0) x = -x;
    if (x >= n) x = 2 * (n - 1) - x;
    if (x < 0) x = -x;
    return x < 0 ? 0 : (x >= n ? n - 1 : x);
}

/* ---------------------------------------------------------------------------------------------- *
 * The raw denoiser (web/lib/denoise.js)
 * ---------------------------------------------------------------------------------------------- */

#define DN_LEVELS 4        /* scales: the last blur is 8 blocks (16 pixels of the mosaic) */
#define DN_LUMA   1.0f     /* how many of the noise's own strength a brightness layer must exceed */
#define DN_FINE   1.0f     /* ...a difference's finest layer (colour and finest detail together) */
#define DN_CHROMA 1.2f     /* ...a difference's coarser layers (colour) */

/* A plane blurred with 1-2-1 along rows and columns, its taps `step` apart, mirrored at the edges
 * (denoise.js's blur). tmp: a plane's room. */
static void dn_blur(const float *src, float *dst, float *tmp, int w, int h, int step)
{
    #pragma omp parallel for
    for (int y = 0; y < h; ++y)
    {
        const float *s = src + (size_t)y * w;
        float *t = tmp + (size_t)y * w;
        for (int x = 0; x < w; ++x)
            t[x] = 0.25f * (s[mirror(x - step, w)] + s[mirror(x + step, w)]) + 0.5f * s[x];
    }
    #pragma omp parallel for
    for (int y = 0; y < h; ++y)
    {
        const float *u = tmp + (size_t)mirror(y - step, h) * w;
        const float *c = tmp + (size_t)y * w;
        const float *d = tmp + (size_t)mirror(y + step, h) * w;
        float *o = dst + (size_t)y * w;
        for (int x = 0; x < w; ++x) o[x] = 0.25f * (u[x] + d[x]) + 0.5f * c[x];
    }
}

/* The noise a layer carries, as a share of a sample's: the a trous split of white noise with the
 * 1-2-1 kernel, worked out on a lone sample (the root of the sum of the layer's squared responses).
 * denoise.js's layerNoise, in doubles as there. */
static int dn_layer_noise(int levels, double *share)
{
    int size = 1 << (levels + 3), n = size * size, mid = (size >> 1) * size + (size >> 1);
    double *c = (double *)calloc((size_t)n * 3, sizeof(double));
    if (!c) return 0;
    double *next = c + n, *t = c + 2 * n;
    c[mid] = 1.0;
    for (int j = 0; j < levels; ++j)
    {
        int step = 1 << j;
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x)
                t[y * size + x] = 0.25 * (c[y * size + mirror(x - step, size)] + c[y * size + mirror(x + step, size)])
                                + 0.5 * c[y * size + x];
        for (int y = 0; y < size; ++y)
        {
            int u = mirror(y - step, size), d = mirror(y + step, size);
            for (int x = 0; x < size; ++x)
                next[y * size + x] = 0.25 * (t[u * size + x] + t[d * size + x]) + 0.5 * t[y * size + x];
        }
        double sum = 0.0;
        for (int i = 0; i < n; ++i) { double e = c[i] - next[i]; sum += e * e; }
        share[j] = sqrt(sum);
        memcpy(c, next, (size_t)n * sizeof(double));
    }
    free(c);
    return 1;
}

/* A plane's scales weighed against the noise (denoise.js's clean), into `out`: `sigma` a sample's
 * noise in it, k[j] how many noise strengths layer j must exceed. work: four planes' room. */
static void dn_clean(const float *plane, float *out, float *work, int w, int h, float sigma,
                     const float *k, const double *share)
{
    size_t n = (size_t)w * h;
    float *cur = work, *next = work + n, *tmp = work + 2 * n, *sq = work + 3 * n;
    memcpy(cur, plane, n * sizeof(float));
    memset(out, 0, n * sizeof(float));
    for (int j = 0; j < DN_LEVELS; ++j)
    {
        int step = 1 << j;
        dn_blur(cur, next, tmp, w, h, step);
        float s = k[j] * sigma * (float)share[j];
        float noise = s * s;
        if (!(noise > 0.0f))
        {
            #pragma omp parallel for
            for (int i = 0; i < (int)n; ++i) out[i] += cur[i] - next[i];
        }
        else
        {
            #pragma omp parallel for
            for (int i = 0; i < (int)n; ++i) { float d = cur[i] - next[i]; sq[i] = d * d; }
            #pragma omp parallel for
            for (int y = 0; y < h; ++y)
            {
                const float *r0 = sq + (size_t)mirror(y - step, h) * w;
                const float *r1 = sq + (size_t)y * w;
                const float *r2 = sq + (size_t)mirror(y + step, h) * w;
                for (int x = 0; x < w; ++x)
                {
                    int x0 = mirror(x - step, w), x1 = mirror(x + step, w);
                    float mean = (r0[x0] + r0[x] + r0[x1] + r1[x0] + r1[x] + r1[x1] + r2[x0] + r2[x] + r2[x1]) / 9.0f;
                    float picture = mean - noise;                      /* the layer's strength that isn't noise */
                    if (picture < 0.0f) picture = 0.0f;
                    size_t i = (size_t)y * w + x;
                    out[i] += (cur[i] - next[i]) * picture / (picture + noise);
                }
            }
        }
        float *swap = cur; cur = next; next = swap;
    }
    #pragma omp parallel for
    for (int i = 0; i < (int)n; ++i) out[i] += cur[i];
}

int vsdf_raw_denoise(float *m, int width, int height, int cfa_x, int cfa_y, const float wb[3],
                     float a, float b, float strength)
{
    if (!(a > 0.0f) || !(strength > 0.0f)) return 0;
    int bw = width >> 1, bh = height >> 1;
    if (bw < 1 || bh < 1) return 0;
    size_t n = (size_t)bw * bh;

    float m0 = b / a;
    if (!(m0 > VSDF_FLOOR)) m0 = VSDF_FLOOR;
    /* The four samples of a block by place, [0] top left ... [3] bottom right: each one's colour, its
     * noise variance in the root's domain (a x wb / 4), and its offset under the root (m0 x wb: a
     * sample multiplied by wb had its read noise multiplied too, so its root's noise is a x wb / 4 at
     * every level) */
    float variance[4], offset[4];
    for (int s = 0; s < 4; ++s)
    {
        int qx = ((s & 1) + cfa_x) & 1, qy = ((s >> 1) + cfa_y) & 1;
        int colour = (qx == 0 && qy == 0) ? 0 : (qx == 1 && qy == 1) ? 2 : 1;
        variance[s] = a * wb[colour] / 4.0f;
        offset[s] = m0 * wb[colour];
    }
    float sigma = sqrtf((variance[0] + variance[1] + variance[2] + variance[3]) / 4.0f);

    double share[DN_LEVELS];
    float *mem = (float *)malloc(n * 12 * sizeof(float));
    if (!mem || !dn_layer_noise(DN_LEVELS, share)) { free(mem); return 2; }
    float *L = mem, *H = mem + n, *V = mem + 2 * n, *D = mem + 3 * n;
    float *L2 = mem + 4 * n, *H2 = mem + 5 * n, *V2 = mem + 6 * n, *D2 = mem + 7 * n, *work = mem + 8 * n;

    /* Each 2x2 block as four numbers: its brightness and three differences (a Hadamard transform:
     * orthonormal, so each carries the same noise) */
    #pragma omp parallel for
    for (int y = 0; y < bh; ++y)
    {
        const float *r0 = m + (size_t)(2 * y) * width, *r1 = r0 + width;
        for (int x = 0; x < bw; ++x)
        {
            float t0 = sqrtf(fmaxf(r0[2 * x] + offset[0], 0.0f)), t1 = sqrtf(fmaxf(r0[2 * x + 1] + offset[1], 0.0f));
            float t2 = sqrtf(fmaxf(r1[2 * x] + offset[2], 0.0f)), t3 = sqrtf(fmaxf(r1[2 * x + 1] + offset[3], 0.0f));
            size_t o = (size_t)y * bw + x;
            L[o] = 0.5f * (t0 + t1 + t2 + t3); H[o] = 0.5f * (t0 - t1 + t2 - t3);
            V[o] = 0.5f * (t0 + t1 - t2 - t3); D[o] = 0.5f * (t0 - t1 - t2 + t3);
        }
    }

    /* The coarser scales of the differences are colour only, and cleaned harder */
    float kLuma[DN_LEVELS], kDiff[DN_LEVELS];
    for (int j = 0; j < DN_LEVELS; ++j)
    {
        kLuma[j] = strength * DN_LUMA;
        kDiff[j] = strength * (j == 0 ? DN_FINE : DN_CHROMA);
    }
    dn_clean(L, L2, work, bw, bh, sigma, kLuma, share);
    dn_clean(H, H2, work, bw, bh, sigma, kDiff, share);
    dn_clean(V, V2, work, bw, bh, sigma, kDiff, share);
    dn_clean(D, D2, work, bw, bh, sigma, kDiff, share);

    /* Back: the blocks' four numbers to their four samples, the squares. The square of a mean of roots
     * is under the mean by the noise taken out: put back. (An odd last row or column stays.) */
    #pragma omp parallel for
    for (int y = 0; y < bh; ++y)
    {
        float *r0 = m + (size_t)(2 * y) * width, *r1 = r0 + width;
        for (int x = 0; x < bw; ++x)
        {
            size_t o = (size_t)y * bw + x;
            float l = L2[o], hh = H2[o], v = V2[o], d = D2[o];
            float t0 = 0.5f * (l + hh + v + d), t1 = 0.5f * (l - hh + v - d);
            float t2 = 0.5f * (l + hh - v - d), t3 = 0.5f * (l - hh - v + d);
            r0[2 * x]     = t0 * t0 - offset[0] + variance[0];
            r0[2 * x + 1] = t1 * t1 - offset[1] + variance[1];
            r1[2 * x]     = t2 * t2 - offset[2] + variance[2];
            r1[2 * x + 1] = t3 * t3 - offset[3] + variance[3];
        }
    }
    free(mem);
    return 0;
}

/* ---------------------------------------------------------------------------------------------- *
 * The colour cleaner (web/lib/chroma.js, its colour part; cSmall 1: every scale in the whole picture)
 * ---------------------------------------------------------------------------------------------- */

#define CC_LEVELS 6        /* scales: the widest reaches 32 pixels each way, 63 in all */
#define CC_RANGE  6.0f     /* colour differing by this many of its noise (x strength) is an edge of colour */
#define CC_LUMA   3.0f     /* brightness differing by this many of its noise is an edge of the picture */
#define CC_NOISE  0.6f     /* the noise of a debayered colour difference, as a share of a sample pair's */
#define CC_FALL   0.6f     /* ...and how it falls from one scale to the next */
#define CC_BIAS   1.0f     /* how much of the shift is put back */

float vsdf_noise_left(float luma)
{
    if (!(luma > 0.0f)) return 1.0f;
    return 1.0f - fminf(luma, 1.0f) * (1.0f - VSDF_RESIDUAL_VARIANCE);
}

/* e^x for x <= 0, to a float's precision (relative error about 1e-7), in arithmetic alone so that a
 * loop of it is made into vectors: 2^t, t = x log2(e), as 2^i (into the exponent's bits) times
 * 2^f, f = t - i in -1/2..1/2, by its series to the 6th power. Where e^x is under 2^-115 (a weight
 * that counts for nothing beside the pixel's own, which is 4) it is about 2^-115. */
static inline float cc_exp(float x)
{
    x = x < -80.0f ? -80.0f : x;
    float t = x * 1.44269504f;
    int i = (int)(t - 0.5f);                        /* t <= 0: rounded to the nearest */
    float z = (t - (float)i) * 0.693147181f;
    float p = 1.0f + z * (1.0f + z * (0.5f + z * (0.166666667f + z * (0.0416666667f + z * (0.00833333333f + z * 0.00138888889f)))));
    int32_t n;
    memcpy(&n, &p, sizeof n);
    n += i * (1 << 23);
    memcpy(&p, &n, sizeof p);
    return p;
}

/* One pixel of a scale: the two differences over 3x3 from the rows u, c, d (row pointers into cr,
 * cb, guide) at the columns l, x, r (chroma.js's scale) */
#define CC_TAP(ROW, COL, H)                                                                          \
    {                                                                                                \
        float q_r = cr##ROW[COL], q_b = cb##ROW[COL];                                                \
        float dr = q_r - r0, db = q_b - b0, dl = gd##ROW[COL] - g0;                                  \
        float wt = (H) * cc_exp(-(dr * dr + db * db) * colourScale - dl * dl * lumaScale);           \
        sr += wt * q_r; sb += wt * q_b; weights += wt;                                               \
    }
#define CC_PIXEL(L, X, R)                                                                            \
    {                                                                                                \
        float r0 = crc[X], b0 = cbc[X], g0 = gdc[X];                                                 \
        float sr = 0.0f, sb = 0.0f, weights = 0.0f;                                                  \
        CC_TAP(u, L, 1.0f) CC_TAP(u, X, 2.0f) CC_TAP(u, R, 1.0f)                                     \
        CC_TAP(c, L, 2.0f) CC_TAP(c, X, 4.0f) CC_TAP(c, R, 2.0f)                                     \
        CC_TAP(d, L, 1.0f) CC_TAP(d, X, 2.0f) CC_TAP(d, R, 1.0f)                                     \
        o_r[X] = sr / weights;                                                                       \
        o_b[X] = sb / weights;                                                                       \
    }

#if (defined(__GNUC__) || defined(__clang__)) && !defined(VSDF_NO_SIMD)
/* The same, four pixels at a time, in the compiler's vectors (SSE on x86, NEON on ARM): the same
 * arithmetic in the same order as cc_exp and CC_PIXEL. VSDF_NO_SIMD (as vsdf.c's): plain C only */
#define CC_VECTORS 1
typedef float cc_v4 __attribute__((vector_size(16)));
typedef int32_t cc_i4 __attribute__((vector_size(16)));

static inline cc_v4 cc_load(const float *p) { cc_v4 v; memcpy(&v, p, sizeof v); return v; }
static inline void cc_store(float *p, cc_v4 v) { memcpy(p, &v, sizeof v); }

static inline cc_v4 cc_exp4(cc_v4 x)
{
    const cc_v4 floor4 = { -80.0f, -80.0f, -80.0f, -80.0f };
    cc_i4 under = x < floor4;
    x = (cc_v4)(((cc_i4)x & ~under) | ((cc_i4)floor4 & under));
    cc_v4 t = x * 1.44269504f;
    cc_i4 i = __builtin_convertvector(t - 0.5f, cc_i4);
    cc_v4 z = (t - __builtin_convertvector(i, cc_v4)) * 0.693147181f;
    cc_v4 p = 1.0f + z * (1.0f + z * (0.5f + z * (0.166666667f + z * (0.0416666667f + z * (0.00833333333f + z * 0.00138888889f)))));
    return (cc_v4)((cc_i4)p + i * (1 << 23));
}

#define CC_TAP4(ROW, OFF, H)                                                                         \
    {                                                                                                \
        cc_v4 q_r = cc_load(cr##ROW + x + (OFF)), q_b = cc_load(cb##ROW + x + (OFF));                \
        cc_v4 dr = q_r - r0, db = q_b - b0, dl = cc_load(gd##ROW + x + (OFF)) - g0;                  \
        cc_v4 wt = (H) * cc_exp4(-(dr * dr + db * db) * colourScale - dl * dl * lumaScale);          \
        sr += wt * q_r; sb += wt * q_b; weights += wt;                                               \
    }
#endif

/* One scale: the two differences over 3x3, its pixels `step` apart, a neighbour counting by how
 * little its colour and the brightness around it differ (chroma.js's scale). The columns a step
 * from the edges mirrored; between them no test at all, four pixels at a time where it can. */
static void cc_scale(const float *cr, const float *cb, float *cr2, float *cb2, const float *guide,
                     int w, int h, int step, float colourScale, float lumaScale)
{
    int lo = step < w ? step : w, hi = w - step > lo ? w - step : lo;
    #pragma omp parallel for
    for (int y = 0; y < h; ++y)
    {
        size_t ru = (size_t)mirror(y - step, h) * w, rc = (size_t)y * w, rd = (size_t)mirror(y + step, h) * w;
        const float *cru = cr + ru, *crc = cr + rc, *crd = cr + rd;
        const float *cbu = cb + ru, *cbc = cb + rc, *cbd = cb + rd;
        const float *gdu = guide + ru, *gdc = guide + rc, *gdd = guide + rd;
        float *o_r = cr2 + rc, *o_b = cb2 + rc;
        for (int x = 0; x < lo; ++x)
        {
            int l = mirror(x - step, w), r = mirror(x + step, w);
            CC_PIXEL(l, x, r)
        }
        int x = lo;
#ifdef CC_VECTORS
        for (; x + 4 <= hi; x += 4)
        {
            cc_v4 r0 = cc_load(crc + x), b0 = cc_load(cbc + x), g0 = cc_load(gdc + x);
            cc_v4 sr = { 0, 0, 0, 0 }, sb = { 0, 0, 0, 0 }, weights = { 0, 0, 0, 0 };
            CC_TAP4(u, -step, 1.0f) CC_TAP4(u, 0, 2.0f) CC_TAP4(u, step, 1.0f)
            CC_TAP4(c, -step, 2.0f) CC_TAP4(c, 0, 4.0f) CC_TAP4(c, step, 2.0f)
            CC_TAP4(d, -step, 1.0f) CC_TAP4(d, 0, 2.0f) CC_TAP4(d, step, 1.0f)
            cc_store(o_r + x, sr / weights);
            cc_store(o_b + x, sb / weights);
        }
#endif
        for (; x < hi; ++x)
            CC_PIXEL(x - step, x, x + step)
        for (x = hi; x < w; ++x)
        {
            int l = mirror(x - step, w), r = mirror(x + step, w);
            CC_PIXEL(l, x, r)
        }
    }
}

int vsdf_chroma_clean(float *rgb, int width, int height, const float wb[3], float a, float b,
                      float strength, float share)
{
    if (!(a > 0.0f) || !(strength > 0.0f) || width < 1 || height < 1) return 0;
    size_t n = (size_t)width * height;

    float m0 = b / a;
    if (!(m0 > VSDF_FLOOR)) m0 = VSDF_FLOOR;
    /* A sample's noise variance in the root's domain, per colour */
    float v[3] = { a * wb[0] / 4.0f, a * wb[1] / 4.0f, a * wb[2] / 4.0f };
    /* The brightness held ('quiet'): a share of each colour by how little noise it has, summing to 1 */
    float sum = 1.0f / v[0] + 2.0f / v[1] + 1.0f / v[2];
    float ya = (1.0f / v[0]) / sum, yc = (1.0f / v[2]) / sum, yb = 1.0f - ya - yc;

    float *mem = (float *)malloc(n * 6 * sizeof(float));
    if (!mem) return 2;
    float *Y = mem, *cr = mem + n, *cb = mem + 2 * n, *cr2 = mem + 3 * n, *cb2 = mem + 4 * n, *guide = mem + 5 * n;

    /* Each pixel's roots as brightness and two colour differences */
    #pragma omp parallel for
    for (int i = 0; i < (int)n; ++i)
    {
        float r = sqrtf(fmaxf(rgb[3 * (size_t)i] + m0, 0.0f));
        float g = sqrtf(fmaxf(rgb[3 * (size_t)i + 1] + m0, 0.0f));
        float bl = sqrtf(fmaxf(rgb[3 * (size_t)i + 2] + m0, 0.0f));
        Y[i] = ya * r + yb * g + yc * bl;
        cr[i] = g - r;
        cb[i] = g - bl;
    }
    /* The brightness to go by: Y over 3x3 (1-2-1 each way) */
    #pragma omp parallel for
    for (int y = 0; y < height; ++y)
    {
        const float *u = Y + (size_t)mirror(y - 1, height) * width, *c = Y + (size_t)y * width;
        const float *d = Y + (size_t)mirror(y + 1, height) * width;
        float *o = guide + (size_t)y * width;
        for (int x = 0; x < width; ++x)
        {
            int l = mirror(x - 1, width), r = mirror(x + 1, width);
            o[x] = (4.0f * c[x] + 2.0f * (c[l] + c[r] + u[x] + d[x]) + u[l] + u[r] + d[l] + d[r]) / 16.0f;
        }
    }

    float vMean = (v[0] + 2.0f * v[1] + v[2]) / 4.0f;
    float lumaScale = 1.0f / fmaxf(CC_LUMA * CC_LUMA * (36.0f / 256.0f) * vMean, 1e-12f);
    /* The noise of the two differences together (a green and a red sample's, a green and a blue's) */
    float pair = sqrtf(v[1] + v[0] + v[1] + v[2]);
    float fall = 1.0f;
    for (int j = 0; j < CC_LEVELS; ++j)
    {
        float e = CC_RANGE * strength * CC_NOISE * pair * fall;
        cc_scale(cr, cb, cr2, cb2, guide, width, height, 1 << j, 1.0f / fmaxf(e * e, 1e-12f), lumaScale);
        float *t = cr; cr = cr2; cr2 = t;
        t = cb; cb = cb2; cb2 = t;
        fall *= CC_FALL;
    }

    /* Back. Y as it came; the shift smoothing roots made put back: each colour's own noise less the
     * noise left in it (Y's), times the share of the frame's noise still in the picture */
    float vY = ya * ya * v[0] + yb * yb * v[1] + yc * yc * v[2];
    float add[3];
    for (int c = 0; c < 3; ++c) add[c] = CC_BIAS * share * (v[c] - vY);
    #pragma omp parallel for
    for (int i = 0; i < (int)n; ++i)
    {
        float g = fmaxf(Y[i] + ya * cr[i] + yc * cb[i], 0.0f);
        float r = fmaxf(g - cr[i], 0.0f), bl = fmaxf(g - cb[i], 0.0f);
        rgb[3 * (size_t)i]     = r * r - m0 + add[0];
        rgb[3 * (size_t)i + 1] = g * g - m0 + add[1];
        rgb[3 * (size_t)i + 2] = bl * bl - m0 + add[2];
    }
    free(mem);
    return 0;
}

/* ---------------------------------------------------------------------------------------------- *
 * The noise, measured on a frame (tools/noise.js, for one frame of a clip)
 * ---------------------------------------------------------------------------------------------- */

#define MN_BLOCKS    16       /* a tile: 16 x 16 blocks of 2 x 2 */
#define MN_CLIP      0.98f    /* a tile reaching this is near clipping, where the noise is cut off */
#define MN_DARKEST   0.004f   /* tiles darker than this are left out (tools/noise.js: 60 of 14 bits) */
#define MN_PER_LEVEL 8        /* tiles a level needs */
#define MN_M0_MAX    0.05f    /* the largest b / a taken (the measured bodies: 0.005 to 0.015) */

typedef struct { int bin; float level, variance; } mn_tile;

static int mn_compare(const void *pa, const void *pb)
{
    const mn_tile *ta = (const mn_tile *)pa, *tb = (const mn_tile *)pb;
    /* (the tiles come from the threads in any order: a full order, so a frame measures the same) */
    if (ta->bin != tb->bin) return ta->bin < tb->bin ? -1 : 1;
    if (ta->variance != tb->variance) return ta->variance < tb->variance ? -1 : 1;
    return ta->level < tb->level ? -1 : (ta->level > tb->level ? 1 : 0);
}

int vsdf_measure_noise(const float *m, int width, int height, int cfa_x, int cfa_y, float *a, float *b)
{
    const int tile = MN_BLOCKS * 2;
    int tx_count = width / tile, ty_count = height / tile;
    if (tx_count < 1 || ty_count < 1) return 0;
    mn_tile *tiles = (mn_tile *)malloc((size_t)tx_count * ty_count * sizeof(mn_tile));
    if (!tiles) return 0;

    /* The two greens of a block: beside red in its row, and under (or over) it in its column */
    int rx = cfa_x & 1, ry = cfa_y & 1;
    size_t first = (size_t)ry * width + (1 - rx), second = (size_t)(1 - ry) * width + rx;
    int count = 0;
    #pragma omp parallel for
    for (int t = 0; t < tx_count * ty_count; ++t)
    {
        int ty = (t / tx_count) * tile, tx = (t % tx_count) * tile;
        double sum = 0.0, sumD = 0.0, sumD2 = 0.0;
        float top = -1.0f;
        for (int y = 0; y < MN_BLOCKS; ++y)
        {
            for (int x = 0; x < MN_BLOCKS; ++x)
            {
                size_t p = (size_t)(ty + y * 2) * width + tx + x * 2;
                float g1 = m[p + first], g2 = m[p + second];
                double d = (double)g1 - g2;
                sum += (double)g1 + g2; sumD += d; sumD2 += d * d;
                if (g1 > top) top = g1;
                if (g2 > top) top = g2;
            }
        }
        const int nb = MN_BLOCKS * MN_BLOCKS;
        double level = sum / (2.0 * nb);
        if (top >= MN_CLIP || level < MN_DARKEST) continue;
        double variance = (sumD2 - sumD * sumD / nb) / (nb - 1) / 2.0;
        mn_tile one = { (int)lround(log2(level) * 2.0), (float)level, (float)variance };   /* half stops */
        int at;
        #pragma omp atomic capture
        at = count++;
        tiles[at] = one;
    }
    qsort(tiles, (size_t)count, sizeof(mn_tile), mn_compare);

    /* Per level the quiet quarter of its tiles (texture only adds to a tile's variance, so the quiet
     * tiles are the flat ones): their mean level and the middle one's variance (the 12th percentile,
     * as tools/noise.js: the tables' noise is measured so, and the denoisers are tuned on it) */
    double S = 0, Sx = 0, Sy = 0, Sxx = 0, Sxy = 0, lo = 1e30, hi = 0;
    int points = 0;
    for (int i = 0; i < count;)
    {
        int j = i;
        while (j < count && tiles[j].bin == tiles[i].bin) ++j;
        int in_level = j - i;
        if (in_level >= MN_PER_LEVEL)
        {
            int quiet = in_level / 4 > 4 ? in_level / 4 : 4;
            double level = 0.0;
            for (int k = 0; k < quiet; ++k) level += tiles[i + k].level;
            level /= quiet;
            double variance = tiles[i + quiet / 2].variance;
            if (variance > 0.0)
            {
                double w = sqrt((double)in_level) / (variance * variance);   /* relative errors alike */
                S += w; Sx += w * level; Sy += w * variance; Sxx += w * level * level; Sxy += w * level * variance;
                if (level < lo) lo = level;
                if (level > hi) hi = level;
                ++points;
            }
        }
        i = j;
    }
    free(tiles);
    /* At least three levels over two stops: a line can be drawn */
    if (points < 3 || hi < 4.0 * lo) return 0;

    double det = S * Sxx - Sx * Sx;
    if (!(det > 0.0)) return 0;
    double ga = (S * Sxy - Sx * Sy) / det, gb = (Sxx * Sy - Sx * Sxy) / det;
    if (gb < 0.0) { gb = 0.0; ga = Sxy / Sxx; }            /* a start under 0: the line through 0 */
    if (!(ga > 0.0) || !isfinite(ga)) return 0;
    if (gb > MN_M0_MAX * ga) gb = MN_M0_MAX * ga;
    *a = (float)ga;
    *b = (float)gb;
    return 1;
}

/* ---------------------------------------------------------------------------------------------- *
 * The measured bodies (web/lib/noise-model.js): variance = gain x (value - black) + read^2, raw
 * units of 14 bits
 * ---------------------------------------------------------------------------------------------- */

typedef struct { int iso; float read, gain; } nm_point;

/* 5D Mark III, 588 stills, 14 bits, black 2047, white about 15100 */
static const nm_point nm_5d3[] = {
    { 100, 6.26f, 0.2330f }, { 125, 7.82f, 0.2718f }, { 160, 5.27f, 0.2825f }, { 200, 6.73f, 0.3768f },
    { 250, 8.87f, 0.4517f }, { 320, 5.76f, 0.5779f }, { 400, 7.14f, 0.7183f }, { 500, 9.01f, 0.8999f },
    { 640, 6.66f, 1.1327f }, { 800, 8.21f, 1.3900f }, { 1000, 10.42f, 1.7666f }, { 1250, 8.90f, 2.2572f },
    { 1600, 11.09f, 2.7627f }, { 2000, 13.96f, 3.4075f }, { 2500, 13.70f, 4.3353f }, { 3200, 17.14f, 5.4300f },
    { 4000, 21.81f, 6.8397f }, { 5000, 26.76f, 8.7859f }, { 6400, 33.35f, 10.8644f },
};
/* EOS M, 62 stills, 14 bits, black 2047 */
static const nm_point nm_eosm[] = {
    { 100, 7.82f, 0.6118f }, { 125, 9.90f, 0.5835f }, { 160, 6.58f, 0.8167f }, { 200, 8.29f, 1.0260f },
    { 320, 8.17f, 1.5508f }, { 400, 10.28f, 1.8176f }, { 500, 12.78f, 2.1970f }, { 640, 11.66f, 2.8735f },
    { 800, 14.67f, 3.5034f }, { 1600, 24.87f, 6.6648f },
};
/* 7D, six stills, 14 bits: a first figure only */
static const nm_point nm_7d[] = {
    { 1600, 20.61f, 6.4204f }, { 2000, 25.73f, 7.8982f }, { 2500, 28.90f, 8.9090f }, { 3200, 34.95f, 10.8790f },
};

static const struct { const char *name; const nm_point *table; int n; } nm_bodies[] = {
    { "Canon EOS 5D Mark III", nm_5d3, (int)(sizeof(nm_5d3) / sizeof(nm_5d3[0])) },   /* the reference: first */
    { "Canon EOS M", nm_eosm, (int)(sizeof(nm_eosm) / sizeof(nm_eosm[0])) },
    { "Canon EOS 7D", nm_7d, (int)(sizeof(nm_7d) / sizeof(nm_7d[0])) },
};

/* The measured ISO nearest to `iso` (in stops) */
static int nm_nearest(const nm_point *table, int n, int iso)
{
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (fabs(log((double)table[i].iso / iso)) < fabs(log((double)table[best].iso / iso))) best = i;
    return best;
}

/* The camera's name as the clip has it, padding at its end left out */
static int nm_same_name(const char *clip, const char *name)
{
    size_t len = strlen(name);
    if (strncmp(clip, name, len) != 0) return 0;
    for (const char *p = clip + len; *p; ++p) if (*p != ' ') return 0;
    return 1;
}

int vsdf_table_noise(const char *camera, int iso, float range14, float *a, float *b)
{
    if (iso <= 0 || !(range14 > 0.0f)) return 0;
    int body = 0;   /* a body not measured: the 5D Mark III's */
    for (int i = 0; camera && i < (int)(sizeof(nm_bodies) / sizeof(nm_bodies[0])); ++i)
        if (nm_same_name(camera, nm_bodies[i].name)) { body = i; break; }
    const nm_point *table = nm_bodies[body].table;
    int from = nm_nearest(table, nm_bodies[body].n, iso);
    double read = table[from].read, gain = table[from].gain;
    /* An ISO not measured: carried along the 5D Mark III's course from the body's nearest one */
    if (table[from].iso != iso && body != 0)
    {
        const nm_point *course = nm_bodies[0].table;
        int to = nm_nearest(course, nm_bodies[0].n, iso), was = nm_nearest(course, nm_bodies[0].n, table[from].iso);
        read *= course[to].read / course[was].read;
        gain *= course[to].gain / course[was].gain;
    }
    *a = (float)(gain / range14);
    *b = (float)((read / range14) * (read / range14));
    return 1;
}
