#ifndef RY_SAMPLER_H
#define RY_SAMPLER_H

    #include "common.h"

    // bilinear fetch of an 8-bit image into normalized rgba (clamp addressing);
    // missing channels are filled with 0 (1 for alpha)
    extern void ry_sampleBilinear(const unsigned char *data, mint_t width, mint_t height, mint_t components,
        mfloat_t u, mfloat_t v, mfloat_t *rgba);

#endif
