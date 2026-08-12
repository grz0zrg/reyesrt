#ifndef RY_LINE_H
#define RY_LINE_H

    #include "renderer.h"

    extern void ry_line(struct ryRenderer *renderer, int x1, int y1, int x2, int y2,
        mfloat_t z1, mfloat_t z2, mfloat_t r, mfloat_t g, mfloat_t b,
        int depth_test, int depth_write);
    extern int ry_lineClip(
        mfloat_t edgeLeft, mfloat_t edgeRight, mfloat_t edgeBottom, mfloat_t edgeTop,
        mfloat_t x1, mfloat_t y1, mfloat_t x2, mfloat_t y2,
        mfloat_t *x1c, mfloat_t *y1c, mfloat_t *x2c, mfloat_t *y2c,
        mfloat_t *t0c, mfloat_t *t1c);
#endif