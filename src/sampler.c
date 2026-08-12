#include "sampler.h"

void ry_sampleBilinear(const unsigned char *data, mint_t width, mint_t height, mint_t components,
    mfloat_t u, mfloat_t v, mfloat_t *rgba) {
    u = u < 0 ? 0 : (u > 1 ? 1 : u);
    v = v < 0 ? 0 : (v > 1 ? 1 : v);

    mfloat_t x = u * (mfloat_t)(width - 1);
    mfloat_t y = v * (mfloat_t)(height - 1);

    mint_t x0 = (mint_t)x;
    mint_t y0 = (mint_t)y;
    mint_t x1 = x0 + 1 < width ? x0 + 1 : x0;
    mint_t y1 = y0 + 1 < height ? y0 + 1 : y0;

    mfloat_t fx = x - (mfloat_t)x0;
    mfloat_t fy = y - (mfloat_t)y0;

    const unsigned char *t00 = data + (x0 + y0 * width) * components;
    const unsigned char *t10 = data + (x1 + y0 * width) * components;
    const unsigned char *t01 = data + (x0 + y1 * width) * components;
    const unsigned char *t11 = data + (x1 + y1 * width) * components;

    for (mint_t c = 0; c < 4; c += 1) {
        if (c < components) {
            mfloat_t top = (mfloat_t)t00[c] + ((mfloat_t)t10[c] - (mfloat_t)t00[c]) * fx;
            mfloat_t bot = (mfloat_t)t01[c] + ((mfloat_t)t11[c] - (mfloat_t)t01[c]) * fx;
            rgba[c] = (top + (bot - top) * fy) / 255.0;
        } else {
            rgba[c] = c == 3 ? 1 : 0;
        }
    }
}
