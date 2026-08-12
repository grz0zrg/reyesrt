#include <stdlib.h>
#include <math.h>

#include "line.h"

#include "renderer.h"

#define _RY_SGN(x) ((x<0)?-1:((x>0)?1:0))
#define _RY_LINE_BIAS(z) ((z) * RY_MPRECISE(1.02) + RY_MPRECISE(0.000001))

static void ry_linePixel(struct ryRenderer *renderer, mint_t px, mint_t py, mfloat_t z,
    mfloat_t r, mfloat_t g, mfloat_t b, int depth_test, int depth_write) {
    const unsigned int index = py * renderer->width + px;

    if (renderer->depthbuffer) {
        if (depth_test && _RY_LINE_BIAS(z) <= renderer->depthbuffer[index]) {
            return;
        }

        if (depth_write && z > renderer->depthbuffer[index]) {
            renderer->depthbuffer[index] = z;
        }
    }

    unsigned char *pix_pointer = renderer->renderbuffer + index * renderer->components;

    *pix_pointer++ = (unsigned char)(r * 255);
    *pix_pointer++ = (unsigned char)(g * 255);
    *pix_pointer++ = (unsigned char)(b * 255);
}

void ry_line(struct ryRenderer *renderer, int x1, int y1, int x2, int y2,
    mfloat_t z1, mfloat_t z2, mfloat_t r, mfloat_t g, mfloat_t b,
    int depth_test, int depth_write) {
    int i, dx, dy, sdx, sdy, dxabs, dyabs, x, y, px, py;

    dx = x2 - x1;
    dy = y2 - y1;
    dxabs = abs(dx);
    dyabs = abs(dy);
    sdx = _RY_SGN(dx);
    sdy = _RY_SGN(dy);
    x = dyabs >> 1;
    y = dxabs >> 1;
    px = x1;
    py = y1;

    const int steps = (dxabs >= dyabs) ? dxabs : dyabs;
    const mfloat_t zstep = steps ? (z2 - z1) / (mfloat_t)steps : 0;
    mfloat_t z = z1;

    ry_linePixel(renderer, px, py, z, r, g, b, depth_test, depth_write);

    if (dxabs >= dyabs) {
        for (i = 0; i < dxabs; i += 1) {
            y += dyabs;
            if (y >= dxabs) {
                y -= dxabs;
                py += sdy;
            }
            px += sdx;
            z += zstep;

            ry_linePixel(renderer, px, py, z, r, g, b, depth_test, depth_write);
        }
    } else {
        for (i = 0; i < dyabs; i += 1) {
            x += dxabs;
            if (x >= dyabs) {
                x -= dyabs;
                px += sdx;
            }
            py += sdy;
            z += zstep;

            ry_linePixel(renderer, px, py, z, r, g, b, depth_test, depth_write);
        }
    }
}

int ry_clipT(mfloat_t num, mfloat_t denom, mfloat_t *tE, mfloat_t *tL) {
    if (denom > -1e-6 && denom < 1e-6) {
        return num <= 0;
    }

    mfloat_t t = num / denom;
    if (denom > 0) {
        if (t > *tL) return 0;
        if (t > *tE) *tE = t;
    } else {
        if (t < *tE) return 0;
        if (t < *tL) *tL = t;
    }
    return 1;
}

// Liang-Barsky : https://hinjang.com/articles/04.html#eight
int ry_lineClip(
    mfloat_t edgeLeft, mfloat_t edgeRight, mfloat_t edgeBottom, mfloat_t edgeTop,
    mfloat_t x1, mfloat_t y1, mfloat_t x2, mfloat_t y2,
    mfloat_t *x1c, mfloat_t *y1c, mfloat_t *x2c, mfloat_t *y2c,
    mfloat_t *t0c, mfloat_t *t1c) {
    mfloat_t dx = x2 - x1;
    mfloat_t dy = y2 - y1;

    *x1c = x1;
    *y1c = y1;
    *x2c = x2;
    *y2c = y2;

    *t0c = 0;
    *t1c = 1;

    if ((dx > -1e-6 && dx < 1e-6) &&
        (dy > -1e-6 && dy < 1e-6) &&
        x1 >= edgeLeft &&
        x1 <= edgeRight &&
        y1 >= edgeBottom &&
        y1 <= edgeTop) {
        return 1;
    }

    mfloat_t t0 = 0.0, t1 = 1.0;
    if (ry_clipT(edgeLeft - x1, dx, &t0, &t1) &&
        ry_clipT(x1 - edgeRight, -dx, &t0, &t1) &&
        ry_clipT(edgeBottom - y1, dy, &t0, &t1) &&
        ry_clipT(y1 - edgeTop, -dy, &t0, &t1)
    ) {
        if (t1 < 1) {
            *x2c = x1 + t1 * dx;
            *y2c = y1 + t1 * dy;
        }
        if (t0 > 0) {
            *x1c += t0 * dx;
            *y1c += t0 * dy;
        }

        *t0c = t0;
        *t1c = t1;

        return 1;
    }
    return 0;
}
