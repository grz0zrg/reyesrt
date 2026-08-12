#ifndef RY_RASTERIZER_H
#define RY_RASTERIZER_H

    #include "renderer.h"
    #include "common.h"

    extern void ry_rasterizeTriangle(const struct ryRenderer *const renderer,
        mfloat_t *const v1, mfloat_t *const v2, mfloat_t *const v3,
        const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3);

    extern void ry_rasterizeTriangleFixed(const struct ryRenderer *const renderer,
        mfloat_t *const v1, mfloat_t *const v2, mfloat_t *const v3,
        const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3);

    extern void ry_rasterizePoints(const struct ryRenderer *const renderer,
        mfloat_t *const v1, mfloat_t *const v2, mfloat_t *const v3,
        const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3);

    extern void ry_triPixLerpColorDepthTest(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c, 
        const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
        const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3);

    extern void ry_triPixLerpColorDepth(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c, 
        const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
        const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3);

    extern void ry_triPixLerpColor(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c, 
        const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
        const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3);

    extern void ry_triPixColorDepthTest(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
        const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
        const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3);

    extern void ry_triPixColorDepth(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
        const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
        const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3);

    extern void ry_triPixDepth(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c, 
        const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
        const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3);

    extern void ry_triPixColor(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
        const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
        const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3);

    extern void ry_triPixColorData(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
        const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
        const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3);

    extern void ry_triPixColorDepthTestData(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
        const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
        const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3);

    extern void ry_triPixColorDepthData(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
        const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
        const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3);

    extern void ry_triPixLerpColorData(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
        const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
        const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3);

    extern void ry_triPixLerpColorDepthTestData(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
        const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
        const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3);

    extern void ry_triPixLerpColorDepthData(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
        const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
        const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3);

#endif