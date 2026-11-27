/* Yeas, we have another background thread */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>

#include "video_mlv.h"
#include "llrawproc/llrawproc.h"
#include "../debayer/debayer.h"
#include "../debayer/vsdf_denoise.h"
#include "../ca_correct/CA_correct_RT.h"
#include "../debayer/wb_conversion.h"

#include "librtprocesswrapper.h"

#define MIN(X, Y) (((X) < (Y)) ? (X) : (Y))
#define MAX(X, Y) (((X) > (Y)) ? (X) : (Y))
#define LIMIT16(X) MAX(MIN(X, 65535), 0)

#ifndef STDOUT_SILENT
#define DEBUG(CODE) CODE
#else
#define DEBUG(CODE)
#endif

/* Guards the clip's noise for VSDF while it is worked out (get_vsdf_noise) */
static pthread_mutex_t vsdf_noise_mutex = PTHREAD_MUTEX_INITIALIZER;

void resetMlvCache(mlvObject_t * video)
{
    resetMlvCachedFrame(video);
    mark_mlv_uncached(video);

    /* What resets the cache may change the raw data (raw corrections, dual ISO, dark frame...):
     * VSDF's noise is worked out again on the next frame */
    pthread_mutex_lock(&vsdf_noise_mutex);
    video->vsdf_noise_state = 0;
    pthread_mutex_unlock(&vsdf_noise_mutex);
}

void setMlvVsdfDenoise(mlvObject_t * video, float luma, float chroma)
{
    video->vsdf_luma = luma;
    video->vsdf_chroma = chroma;
    /* The frames again, the noise as it was: the raw data has not changed */
    resetMlvCachedFrame(video);
    mark_mlv_uncached(video);
}

/* The clip's noise for VSDF and its denoisers (vsdf_denoise.h), worked out once per clip on its
 * middle frame, so that every frame, previewed or exported, gets the same: measured on that frame
 * (vsdf_measure_noise); where it does not tell, the camera's table at the clip's ISO; with dual ISO
 * not known at all (two exposures merged have no one noise): VSDF alone, its denoisers off. One
 * thread works it out, the others wait for it. black16, white16: the levels on the 16 bit scale of
 * getMlvRawFrameFloat. */
static void get_vsdf_noise(mlvObject_t * video, int black16, int white16, float * a, float * b)
{
    pthread_mutex_lock(&vsdf_noise_mutex);
    if (video->vsdf_noise_state == 0)
    {
        int width = getMlvWidth(video);
        int height = getMlvHeight(video);
        float range = (float)(white16 - black16);
        int dual_iso = llrpGetFixRawMode(video) && llrpGetDualIsoMode(video) && video->llrawproc->diso_validity;

        video->vsdf_noise_state = 3;
        video->vsdf_noise_a = 0.0f;
        video->vsdf_noise_b = 0.0f;
        if (!dual_iso && range > 0.0f)
        {
            float measured_a = 0.0f, measured_b = 0.0f;
            float * frame = (float *)malloc((size_t)width * height * sizeof(float));
            if (frame)
            {
                getMlvRawFrameFloat(video, getMlvFrames(video) / 2, frame);
                float scale = 1.0f / range;
                for (size_t i = 0; i < (size_t)width * height; ++i) frame[i] = (frame[i] - black16) * scale;
                if (vsdf_measure_noise(frame, width, height, 0, 0, &measured_a, &measured_b))
                {
                    video->vsdf_noise_state = 1;
                    video->vsdf_noise_a = measured_a;
                    video->vsdf_noise_b = measured_b;
                }
                free(frame);
            }
            if (video->vsdf_noise_state != 1)
            {
                /* The table's units are 14 bits: the 16 bit scale's range is four times that */
                char camera[sizeof(getMlvCamera(video)) + 1];
                memcpy(camera, getMlvCamera(video), sizeof(getMlvCamera(video)));
                camera[sizeof(camera) - 1] = '\0';
                if (vsdf_table_noise(camera, (int)getMlvIso(video), range / 4.0f, &measured_a, &measured_b))
                {
                    video->vsdf_noise_state = 2;
                    video->vsdf_noise_a = measured_a;
                    video->vsdf_noise_b = measured_b;
                }
            }
        }
        DEBUG( printf("\nVSDF noise: %s, a %.4e b %.4e\n", video->vsdf_noise_state == 1 ? "measured on the clip" :
                      video->vsdf_noise_state == 2 ? "camera table" : "not known", video->vsdf_noise_a, video->vsdf_noise_b); )
    }
    *a = video->vsdf_noise_a;
    *b = video->vsdf_noise_b;
    pthread_mutex_unlock(&vsdf_noise_mutex);
}

void disableMlvCaching(mlvObject_t * video)
{
    /* Stop caching and make sure by waiting */
    video->stop_caching = 1;
    while (isMlvObjectCaching(video)) usleep(100);
    /* Remove the memory (it's a tradition in MLV App libraries to leave a couple of bytes) */
    mark_mlv_uncached(video);
    free(video->cache_memory_block);
    video->cache_memory_block = malloc(2);
}

void enableMlvCaching(mlvObject_t * video)
{
    /* This will reset the memory and start cache thread */
    video->stop_caching = 0;
    setMlvRawCacheLimitMegaBytes(video, video->cache_limit_mb);
}

/* Hmmmm, did anyone need 2 ways of doing this? */

/* What I call MegaBytes is actually MebiBytes! I'm so upset to find that out :( */
void setMlvRawCacheLimitMegaBytes(mlvObject_t * video, uint64_t megaByteLimit)
{
    uint64_t frame_pix   = getMlvWidth(video) * getMlvHeight(video) * 3;
    uint64_t frame_size  = frame_pix * sizeof(uint16_t);
    uint64_t bytes_limit = megaByteLimit * (1 << 20);

    video->cache_limit_mb = megaByteLimit;
    video->cache_limit_bytes = bytes_limit;

    /* Protection against zero division, cuz that causes "Floating point exception: 8"... 
     * ...LOL there's not even a floating point in sight */
    if (isMlvActive(video) && frame_size != 0)
    {
        uint64_t cache_whole = frame_size * getMlvFrames(video);
        uint64_t frame_limit = MIN(bytes_limit, cache_whole) / frame_size;

        video->cache_limit_frames = frame_limit;

        DEBUG( printf("\nEnough memory allowed to cache %i frames (%i MiB)\n\n", (int)frame_limit, (int)megaByteLimit); )

        /* Stop all cache for a bit */
        int has_caching = 0;
        if (!video->stop_caching || isMlvObjectCaching(video))
        {
            has_caching = 1;
            video->stop_caching = 1;
            while (video->cache_thread_count) usleep(100);
        }

        /* Resize cache block - to maximum allowed or enough to fit whole clip if it is smaller */
        video->cache_memory_block = realloc(video->cache_memory_block, MIN(bytes_limit, cache_whole));
        /* Array of frame pointers within the memory block */
        video->rgb_raw_frames = realloc(video->rgb_raw_frames, frame_limit * sizeof(uint16_t *));
        for (uint64_t i = 0; i < getMlvRawCacheLimitFrames(video); ++i) video->rgb_raw_frames[i] = video->cache_memory_block + (frame_pix * i);

        /* Restart caching if it had caching before */
        if (has_caching)
        {
            video->stop_caching = 0;
            /* Begin updating cached frames */
            for (int i = 0; i < video->cpu_cores; ++i)
            {
                add_mlv_cache_thread(video);
            }
        }
    }

    /* No else - if video is not active we won't waste RAM */
}

/* Not recommended */
void setMlvRawCacheLimitFrames(mlvObject_t * video, uint64_t frameLimit)
{
    uint64_t frame_pix   = getMlvWidth(video) * getMlvHeight(video) * 3;
    uint64_t frame_size  = frame_pix * sizeof(uint16_t);

    /* Do only if clip is loaded */
    if (isMlvActive(video) && frame_size != 0)
    {
        uint64_t bytes_limit = frame_size * frameLimit;
        uint64_t mbyte_limit = bytes_limit / (1 << 20);
        uint64_t cache_whole = frame_size * getMlvFrames(video);

        video->cache_limit_bytes = bytes_limit;
        video->cache_limit_mb = mbyte_limit;
        video->cache_limit_frames = frameLimit;

        /* Stop all cache for a bit */
        int has_caching = 0;
        if (!video->stop_caching || isMlvObjectCaching(video))
        {
            has_caching = 1;
            video->stop_caching = 1;
            while (video->cache_thread_count) usleep(100);
        }

        /* Resize cache block - to maximum allowed or enough to fit whole clip if it is smaller */
        video->cache_memory_block = realloc(video->cache_memory_block, MIN(bytes_limit, cache_whole));
        /* Array of frame pointers within the memory block */
        video->rgb_raw_frames = realloc(video->rgb_raw_frames, frameLimit * sizeof(uint16_t *));
        for (uint64_t i = 0; i < getMlvRawCacheLimitFrames(video); ++i) video->rgb_raw_frames[i] = video->cache_memory_block + (frame_pix * i);

        /* Restart caching if it had caching before */
        if (has_caching)
        {
            video->stop_caching = 0;
            /* Begin updating cached frames */
            for (int i = 0; i < video->cpu_cores; ++i)
            {
                add_mlv_cache_thread(video);
            }
        }
    }
}

/* Marks all frames as not cached */
void mark_mlv_uncached(mlvObject_t * video)
{
    pthread_mutex_lock( &video->g_mutexFind );
    for (uint64_t i = 0; i < getMlvFrames(video); ++i)
    {
        video->cached_frames[i] = MLV_FRAME_NOT_CACHED;
    }
    pthread_mutex_unlock( &video->g_mutexFind );
}

/* Clears cache by freeing then reallocating (RAM usage down until frames written) */
void clear_mlv_cache(mlvObject_t * video)
{
    mark_mlv_uncached(video);
    free(video->cache_memory_block);
    video->cache_memory_block = malloc(video->cache_limit_bytes);
}

/* Returns 1 on success, or 0 if all are cached */
int find_mlv_frame_to_cache(mlvObject_t * video, uint64_t * index) /* Outputs to *index */
{
    pthread_mutex_lock( &video->g_mutexFind );
    /* If a specific frame was requested */
    if (video->cache_next) 
    {
        *index = video->cache_next;
        video->cache_next = 0;
        pthread_mutex_unlock( &video->g_mutexFind );
        return 1;
    }
    else
    {
        for (uint64_t frame = 0; frame < getMlvRawCacheLimitFrames(video); ++frame)
        {
            /* Return index if it is not cached */
            if (video->cached_frames[frame] == MLV_FRAME_NOT_CACHED)
            {
                *index = frame;
                pthread_mutex_unlock( &video->g_mutexFind );
                return 1;
            }
        }
    }
    pthread_mutex_unlock( &video->g_mutexFind );
    return 0;
}

/* Adds one thread, active total can be checked in mlvObject->cache_thread_count */
void add_mlv_cache_thread(mlvObject_t * video)
{
    pthread_t thread;
    pthread_create(&thread, NULL, (void *)an_mlv_cache_thread, (void *)video);
}

/* Add as many of these as you want :) */
void an_mlv_cache_thread(mlvObject_t * video)
{
    if (!isMlvActive(video)) return;

    pthread_mutex_lock( &video->g_mutexCount );
    video->cache_thread_count++;
    pthread_mutex_unlock( &video->g_mutexCount );

    uint32_t height = getMlvHeight(video);
    uint32_t width = getMlvWidth(video);
    uint32_t pixelsize = width * height;

    /* 2d array uglyness */
    float  * __restrict imagefloat1d = (float *)malloc(pixelsize * sizeof(float));
    float ** __restrict imagefloat2d = (float **)malloc(height * sizeof(float *));
    for (volatile uint32_t y = 0; y < height; ++y) imagefloat2d[y] = (float *)(imagefloat1d+(y*width));
    float  * __restrict red1d = (float *)malloc(pixelsize * sizeof(float));
    float ** __restrict red2d = (float **)malloc(height * sizeof(float *));
    for (volatile uint32_t y = 0; y < height; ++y) red2d[y] = (float *)(red1d+(y*width));
    float  * __restrict green1d = (float *)malloc(pixelsize * sizeof(float));
    float ** __restrict green2d = (float **)malloc(height * sizeof(float *));
    for (volatile uint32_t y = 0; y < height; ++y) green2d[y] = (float *)(green1d+(y*width));
    float  * __restrict blue1d = (float *)malloc(pixelsize * sizeof(float));
    float ** __restrict blue2d = (float **)malloc(height * sizeof(float *));
    for (volatile uint32_t y = 0; y < height; ++y) blue2d[y] = (float *)(blue1d+(y*width));

    pthread_mutex_lock( &video->g_mutexCount );
    amazeinfo_t amaze_params = {
        .rawData =  imagefloat2d,
        .red     =  red2d,
        .green   =  green2d,
        .blue    =  blue2d,
        .winx    =  0,
        .winy    =  0,
        .winw    =  getMlvWidth(video),
        .winh    =  getMlvHeight(video),
        .cfa     =  0
    };
    pthread_mutex_unlock( &video->g_mutexCount );

    while (1 < 2)
    {
        if (video->stop_caching) break;

        uint64_t cache_frame;

        /* If cache finder reurns false, it's time t stop caching */
        if (!find_mlv_frame_to_cache(video, &cache_frame)) break;

        pthread_mutex_lock( &video->g_mutexFind );
        video->cached_frames[cache_frame] = MLV_FRAME_BEING_CACHED;
        pthread_mutex_unlock( &video->g_mutexFind );

        pthread_mutex_lock( &video->cache_mutex ); //cache mutex used first time ;)
        getMlvRawFrameFloat(video, cache_frame, imagefloat1d);
        pthread_mutex_unlock( &video->cache_mutex );

        /* Single thread AMaZE */
        demosaic(&amaze_params);

        /* To 16-bit */
        uint16_t * out = video->rgb_raw_frames[cache_frame];
        for (uint32_t i = 0; i < pixelsize-10; i++)
        {
            uint16_t * pix = out + (i*3);
            pix[0] = (uint16_t)MIN(red1d[i], 65535);
            pix[1] = (uint16_t)MIN(green1d[i], 65535);
            pix[2] = (uint16_t)MIN(blue1d[i], 65535);
        }

        pthread_mutex_lock( &video->g_mutexFind );
        video->cached_frames[cache_frame] = MLV_FRAME_IS_CACHED;
        pthread_mutex_unlock( &video->g_mutexFind );

        DEBUG( printf("Debayered frame %llu/%llu has been cached.\n", cache_frame+1, video->cache_limit_frames); )
    }

    free(red1d);
    free(red2d);
    free(green1d);
    free(green2d);
    free(blue1d);
    free(blue2d);
    free(imagefloat2d);
    free(imagefloat1d);

    pthread_mutex_lock( &video->g_mutexCount );
    video->cache_thread_count--;
    pthread_mutex_unlock( &video->g_mutexCount );
}

/* Gets a freshly debayered frame every time ( temp memory should be Width * Height * sizeof(float) ) */
void get_mlv_raw_frame_debayered( mlvObject_t * video, 
                                  uint64_t frame_index,
                                  float * temp_memory, 
                                  uint16_t * output_frame, 
                                  int debayer_type ) /* 0=bilinear 1=amaze ... */
{
    int width = getMlvWidth(video);
    int height = getMlvHeight(video);

    /* Get the raw data in B&W */
    getMlvRawFrameFloat(video, frame_index, temp_memory);

    wb_convert_info_t wb_info;

    /* WB conversion for ideal debayer result, not for bilinear, easy and non debayer
     * (and not for VSDF, 9: it does its own levels and white balance, debayerVsdf) */
    if( !( debayer_type == 0 || debayer_type == 2 || debayer_type == 3 || debayer_type == 9 ) )
    {
        wb_convert(&wb_info, temp_memory, width, height, getMlvBlackLevel(video));

        /* CA correction, multithreaded, not for bilinear, easy and non debayer because not visible and slow */
        if( video->ca_red <= -0.1 || video->ca_red >= 0.1
         || video->ca_blue <= -0.1 || video->ca_blue >= 0.1 )
        {
            /* 2d array for CA correction */
            float ** __restrict imagefloat2d = (float **)malloc(height * sizeof(float *));
            for (int y = 0; y < height; ++y) imagefloat2d[y] = (float *)(temp_memory+(y*width));

            /* the magic CA correction function */
            /*CA_correct_RT(imagefloat2d, 0, 0, width, height,
                          0, 0, width, height,
                          0, video->ca_red, video->ca_blue);*/ /*auto, red, blue*/

            lrtpCaCorrect( imagefloat2d, 0, 0, width, height,
                           0, 0, video->ca_red, video->ca_blue, 0 );
        }
    }

    /* Debayer */
    if (/*debayer_type == 1 ||*/ debayer_type == 4 || debayer_type == 5 || /*debayer_type == 6 ||*/ debayer_type == 7 || debayer_type == 8)
    {
        //AMaZE and AHD disabled from librtprocess because of bad artifacts
        debayerLibRtProcess(output_frame, temp_memory, width, height, debayer_type, video->processing->cam_matrix);
    }
    else if (debayer_type == 1 )
    {
        debayerAmaze(output_frame, temp_memory, width, height, getMlvCpuCores(video), getMlvBlackLevel(video));
    }
    else if(debayer_type == 2 || debayer_type == 3)
    {
        /* threaded easy types */
        debayerEasy(output_frame, temp_memory, width, height, getMlvCpuCores(video), debayer_type);
    }
    else if (debayer_type == 6 )
    {
        debayerAhd(output_frame, temp_memory, width, height);
    }
    else if (debayer_type == 9 )
    {
        /* VSDF: the levels on the frame's 16 bit scale (getMlvRawFrameFloat's shift), the clip's
         * noise, and its two denoisers around it */
        int shift_val = (llrpHQDualIso(video)) ? 0 : (16 - getMlvBitdepth(video));
        int black16 = getMlvBlackLevel(video) << shift_val;
        int white16 = getMlvWhiteLevel(video) << shift_val;
        float noise_a, noise_b;
        get_vsdf_noise(video, black16, white16, &noise_a, &noise_b);
        debayerVsdf(output_frame, temp_memory, width, height, black16, white16,
                    noise_a, noise_b, video->vsdf_luma, video->vsdf_chroma);
    }
    else
    {
        /* Debayer quickly (bilinearly) */
        debayerBasic(output_frame, temp_memory, width, height, 1);
    }

    /* WB conversion undo for ideal debayer result */
    if( !( debayer_type == 0 || debayer_type == 2 || debayer_type == 3 || debayer_type == 9 ) )
        wb_undo(&wb_info, output_frame, width, height, getMlvBlackLevel(video));
}
