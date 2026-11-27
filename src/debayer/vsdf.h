/* From debayerlab (https://github.com/bouncyball-git/debayerlab), c/vsdf.h, as it is there: the files its
 * comments name (web/lib/vsdf.js, PAPER.md, tools/c-check.js) are that project's. */
/* VSDF, the debayer, in C: web/lib/vsdf.js (the reference) and web/js/vsdf-webgl.js (the shaders)
 * pass for pass, in 32-bit floats as the shaders. Always with vectors: SSE4.1 and AVX2 on x86 (both
 * compiled in whatever flags the build passes; the processor is asked which it has), NEON on 64-bit
 * ARM; another processor does not compile. Plain C only where VSDF_NO_SIMD asks for it by name. One
 * source for all of them (vsdf.c, which includes itself: nothing else to add to a build).
 *
 * The debayer alone: the raw denoiser before it and the colour cleaner after it (web/lib/denoise.js,
 * web/lib/chroma.js) are not here.
 */
#ifndef VSDF_H
#define VSDF_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vsdf_params {
    /* Added to a position, (even, even) is red: (0, 0) for a mosaic that begins red green,
     * (1, 0) for green red, (0, 1) for green blue, (1, 1) for blue green. */
    int cfa_x, cfa_y;
    /* The white balance the mosaic was multiplied by: red, green (1), blue. */
    float wb[3];
    /* The camera's noise: a sample's variance BEFORE the white balance, on the mosaic's scale (0 at
     * black, 1 at white), is noise_a x value + noise_b. noise_a <= 0: not known (every noise term 0).
     * After a raw denoiser both are given times the share of the variance taken to be left (0.09). */
    float noise_a, noise_b;
    /* The detail green borrows from red and blue weighed against its noise: 0 (off), or with a raw
     * denoiser before and a colour cleaner after, 3 x min(luma strength, 1). */
    float shrink;
} vsdf_params;

enum { VSDF_OK = 0, VSDF_TOO_SMALL = 1, VSDF_NO_MEMORY = 2, VSDF_NO_VECTORS = 3 };

/* 1 where the processor running this has the vectors the file was compiled with (an x86 one without
 * SSE4.1, none made since 2011: 0; vsdf_demosaic then returns VSDF_NO_VECTORS and vsdf_create NULL,
 * and the caller debayers some other way). */
int vsdf_supported(void);

/* cfa (0, 0), white balance 1, the noise not known, shrink 0. */
void vsdf_default_params(vsdf_params *params);

/* Debayers `mosaic` (width x height floats, rows from the top: black at 0, white at 1, already
 * multiplied by the white balance; values under 0 and over 1 are taken as they are) into `rgb`
 * (width x height x 3 floats, red green blue per pixel). A measured sample is returned as it came;
 * nothing is clamped. At least 32 x 32 pixels. About 34 bytes of working memory a pixel.
 * Rows are worked on in parallel where the file is compiled with OpenMP. */
int vsdf_demosaic(const float *mosaic, int width, int height, const vsdf_params *params, float *rgb);

/* The same with the working memory kept from one frame to the next (frames of one size: a clip's):
 * vsdf_create (NULL: too small, no memory, or vsdf_supported() is 0), vsdf_run for each frame, vsdf_destroy. Making and
 * letting go of the memory is a tenth of a frame's time, and more on its first use. One context
 * for one frame at a time. */
typedef struct vsdf_context vsdf_context;
vsdf_context *vsdf_create(int width, int height);
int vsdf_run(vsdf_context *context, const float *mosaic, const vsdf_params *params, float *rgb);
void vsdf_destroy(vsdf_context *context);

/* The kind of vector that runs: "AVX2" or "SSE4.1" on x86 (both are compiled; the processor is
 * asked which it has), "NEON" on 64-bit ARM, "C" in a build without vectors. Every kind gives the
 * same picture, to the bit. */
const char *vsdf_simd(void);

/* For tests and timing: run with this kind, "SSE4.1" where the processor would have AVX2 (NULL: the
 * best it has again). 0 where the processor or the build has no such kind; nothing changes then.
 * Not while a frame is being worked on. */
int vsdf_select(const char *simd);

#ifdef __cplusplus
}
#endif

#endif
