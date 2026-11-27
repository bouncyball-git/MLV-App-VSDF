/* VSDF's two denoisers and its noise, in C: the raw denoiser before the debayer ("luma") and the
 * colour cleaner after it ("chroma"), as debayerlab has them around VSDF.
 *
 * Ported from debayerlab (https://github.com/bouncyball-git/debayerlab), whose JavaScript is the
 * reference: web/lib/denoise.js (the raw denoiser), web/lib/chroma.js (the colour cleaner: its colour
 * part only; Texture, Clarity, Sharpen and Dehaze are not here), web/lib/noise-model.js (the measured
 * noise of three bodies) and tools/noise.js (how that was measured: here run on one frame of a clip).
 * debayerlab's PAPER.md, section 5, describes the method.
 *
 * The noise: a sample's variance, on the mosaic's scale (black 0, white 1) BEFORE the white balance,
 * is a x value + b. a <= 0: not known, and the denoisers do nothing.
 *
 * The chain (debayerlab's withSliders, web/lib/vsdf.js):
 *   luma > 0     vsdf_raw_denoise on the mosaic, then VSDF told the noise is VSDF_RESIDUAL_VARIANCE
 *                of what it was
 *   VSDF         shrink = 3 x min(luma, 1) where chroma > 0, else 0
 *   chroma > 0   vsdf_chroma_clean on VSDF's picture, with the frame's noise and
 *                share = vsdf_noise_left(luma)
 */
#ifndef VSDF_DENOISE_H
#define VSDF_DENOISE_H

#ifdef __cplusplus
extern "C" {
#endif

/* The share of a sample's noise variance taken to be left after the raw denoiser (rho = 0.3). */
#define VSDF_RESIDUAL_VARIANCE 0.09f

/* Measures a and b on one frame: `mosaic` width x height floats, black at 0 and white at 1, NOT white
 * balanced; (even, even) + (cfa_x, cfa_y) is red. Half the variance of the difference of the two
 * greens of each 2x2 block, in tiles of 16 x 16 blocks; per half stop of brightness the quietest
 * quarter of the tiles (the flat ones); a weighted line through those levels: a its slope, b its
 * start. Returns 1 with *a and *b set, or 0 where the frame does not tell (too small, too few flat
 * tiles at too few levels, a fit that makes no sense). */
int vsdf_measure_noise(const float *mosaic, int width, int height, int cfa_x, int cfa_y,
                       float *a, float *b);

/* A body's measured noise at an ISO (debayerlab's table; raw units of 14 bits) on the mosaic's 0..1
 * scale, for a frame whose white is `range14` 14-bit units above its black. An ISO the body was not
 * measured at: its nearest one, carried along the 5D Mark III's course; a body not measured: the 5D
 * Mark III's (a guess). Returns 1 with *a and *b set, or 0 where the ISO is not known (<= 0). */
int vsdf_table_noise(const char *camera, int iso, float range14, float *a, float *b);

/* The raw denoiser, in place: `mosaic` multiplied by the white balance wb (green 1), black 0, white
 * 1. strength: luma (0: nothing is done; 1: as measured best). Returns 0, or 2 (no memory) with the
 * mosaic as it was. */
int vsdf_raw_denoise(float *mosaic, int width, int height, int cfa_x, int cfa_y, const float wb[3],
                     float a, float b, float strength);

/* The colour cleaner, in place: `rgb` width x height x 3 floats as VSDF gives them (white balanced by
 * wb, black 0, white 1). strength: chroma (0: off; 1: as measured best). share: the share of the
 * frame's noise still in the picture (vsdf_noise_left). The brightness is left as it came. Returns 0,
 * or 2 (no memory) with the picture as it was. */
int vsdf_chroma_clean(float *rgb, int width, int height, const float wb[3], float a, float b,
                      float strength, float share);

/* The share of the frame's noise left in the picture after the raw denoiser at `luma`. */
float vsdf_noise_left(float luma);

#ifdef __cplusplus
}
#endif

#endif
