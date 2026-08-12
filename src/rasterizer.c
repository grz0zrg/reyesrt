#include "3dmath.h"
#include "rasterizer.h"

mfloat_t ry_lerpDepth(mfloat_t a, mfloat_t b, mfloat_t c, const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3) {
    return a * v1[2] + b * v2[2] + c * v3[2];
}

// perspective correct barycentric weights; v[3] hold clip w after the perspective
void ry_perspectiveWeights(mfloat_t *a, mfloat_t *b, mfloat_t *c,
    const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3) {
    const mfloat_t aw = *a / v1[3];
    const mfloat_t bw = *b / v2[3];
    const mfloat_t cw = *c / v3[3];
    const mfloat_t norm = RY_MPRECISE(1.) / (aw + bw + cw);

    *a = aw * norm;
    *b = bw * norm;
    *c = cw * norm;
}

// LERP
// draw triangle pixel (interpolated colors, depth test, no depth write)
void ry_triPixLerpColorDepthTest(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c, 
    const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    // normalized z
    const mfloat_t z = ry_lerpDepth(a, b, c, v1, v2, v3);
    
    // depth buffer check
    mint_t depthbuffer_index = x + y * renderer->width;
    if (z > renderer->depthbuffer[depthbuffer_index]) {
        ry_triPixLerpColor(renderer, x, y, a, b, c, v1, v2, v3, rgba1, rgba2, rgba3);
    }
}

// draw triangle pixel (with depth and interpolated colors)
void ry_triPixLerpColorDepth(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c, 
    const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    // normalized z
    const mfloat_t z = ry_lerpDepth(a, b, c, v1, v2, v3);
    
    // depth buffer check
    mint_t depthbuffer_index = x + y * renderer->width;
    if (z > renderer->depthbuffer[depthbuffer_index]) {
        renderer->depthbuffer[depthbuffer_index] = z;

        ry_triPixLerpColor(renderer, x, y, a, b, c, v1, v2, v3, rgba1, rgba2, rgba3);
    }
}

// draw triangle pixel (with interpolated colors)
void ry_triPixLerpColor(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c, 
    const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    unsigned int index = x + y * renderer->width;
    unsigned char *pix_pointer = (unsigned char *)(renderer->renderbuffer + index * renderer->components);

    ry_perspectiveWeights(&a, &b, &c, v1, v2, v3);

    mfloat_t   red = a * rgba1[0] + b * rgba2[0] + c * rgba3[0];
    mfloat_t green = a * rgba1[1] + b * rgba2[1] + c * rgba3[1];
    mfloat_t  blue = a * rgba1[2] + b * rgba2[2] + c * rgba3[2];

#ifdef RY_GAMMA_CORRECTED
    *pix_pointer++ = (unsigned char)(RY_MPOW(red, renderer->gammaReciprocal) * 255);
    *pix_pointer++ = (unsigned char)(RY_MPOW(green, renderer->gammaReciprocal) * 255);
    *pix_pointer++ = (unsigned char)(RY_MPOW(blue, renderer->gammaReciprocal) * 255);
#else
    *pix_pointer++ = (unsigned char)(red * 255);
    *pix_pointer++ = (unsigned char)(green * 255);
    *pix_pointer++ = (unsigned char)(blue * 255);
#endif

#if RY_BPP == 4
    mfloat_t alpha = a * rgba1[3] + b * rgba2[3] + c * rgba3[3];
    renderer->alphabuffer[index] = alpha;
#endif
}

// draw pixel (depth)
void ry_triPixDepth(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c, 
    const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    const mfloat_t z = ry_lerpDepth(a, b, c, v1, v2, v3);
    
    // depth buffer check
    mint_t depthbuffer_index = x + y * renderer->width;
    if (z > renderer->depthbuffer[depthbuffer_index]) {
        renderer->depthbuffer[depthbuffer_index] = z;
    }
}

// FLAT
// draw pixel
void ry_triPixColor(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
    const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    unsigned int index = x + y * renderer->width;
    char *pix_pointer = (char *)(renderer->renderbuffer + index * renderer->components);

#ifdef RY_GAMMA_CORRECTED
    *pix_pointer++ = (unsigned char)(RY_MPOW(rgba1[0], renderer->gammaReciprocal) * 255);
    *pix_pointer++ = (unsigned char)(RY_MPOW(rgba1[1], renderer->gammaReciprocal) * 255);
    *pix_pointer++ = (unsigned char)(RY_MPOW(rgba1[2], renderer->gammaReciprocal) * 255);
#else
    *pix_pointer++ = (unsigned char)(rgba1[0] * 255);
    *pix_pointer++ = (unsigned char)(rgba1[1] * 255);
    *pix_pointer++ = (unsigned char)(rgba1[2] * 255);
#endif

#if RY_BPP == 4
    renderer->alphabuffer[index] = rgba1[3];
#endif
}

// draw triangle pixel (depth test; no depth write)
void ry_triPixColorDepthTest(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
    const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    const mfloat_t z = ry_lerpDepth(a, b, c, v1, v2, v3);

    mint_t depthbuffer_index = x + y * renderer->width;
    if (z > renderer->depthbuffer[depthbuffer_index]) {
        ry_triPixColor(renderer, x, y, a, b, c, v1, v2, v3, rgba1, rgba2, rgba3);
    }
}

// draw triangle pixel (with depth)
void ry_triPixColorDepth(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
    const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    const mfloat_t z = ry_lerpDepth(a, b, c, v1, v2, v3);

    // depth buffer check
    mint_t depthbuffer_index = x + y * renderer->width;
    if (z > renderer->depthbuffer[depthbuffer_index]) {
        renderer->depthbuffer[depthbuffer_index] = z;

        ry_triPixColor(renderer, x, y, a, b, c, v1, v2, v3, rgba1, rgba2, rgba3);
    }
}

// FLAT + A/G-buffer / rasterizer output data
// get rasterizer data (allocate as needed)
struct ryRendererRasterizerData *ry_getRasterizerData(const struct ryRenderer *const renderer, mint_t index) {
    struct ryRendererRasterizerData *rasterizerData = renderer->rasterizerbuffer[index];
    struct ryRendererRasterizerData *newRasterizerData;
    if (rasterizerData) {
        newRasterizerData = (struct ryRendererRasterizerData *)malloc(sizeof(struct ryRendererRasterizerData));
        newRasterizerData->next = rasterizerData;
        renderer->rasterizerbuffer[index] = newRasterizerData;
    } else {
        newRasterizerData = (struct ryRendererRasterizerData *)malloc(sizeof(struct ryRendererRasterizerData));
        renderer->rasterizerbuffer[index] = newRasterizerData;
        newRasterizerData->next = NULL;
    }

    newRasterizerData->blend = renderer->blend;

    return newRasterizerData;
}

// rasterizer output
void ry_triPixData(const struct ryRenderer *const renderer, struct ryRendererRasterizerData *rasterizerData, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
    const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    rasterizerData->r = rgba1[0];
    rasterizerData->g = rgba1[1];
    rasterizerData->b = rgba1[2];
    rasterizerData->a = rgba1[3];
}

void ry_triPixColorData(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
    const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    mint_t index = x + y * renderer->width;
    struct ryRendererRasterizerData *rasterizerData = ry_getRasterizerData(renderer, index);
    rasterizerData->z = ry_lerpDepth(a, b, c, v1, v2, v3);

    rasterizerData->r = rgba1[0];
    rasterizerData->g = rgba1[1];
    rasterizerData->b = rgba1[2];
    rasterizerData->a = rgba1[3];
}

// rasterize triangle (depth test; no depth write)
void ry_triPixColorDepthTestData(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
    const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    const mfloat_t z = ry_lerpDepth(a, b, c, v1, v2, v3);

    mint_t index = x + y * renderer->width;
    if (z > renderer->depthbuffer[index]) {
        struct ryRendererRasterizerData *rasterizerData = ry_getRasterizerData(renderer, index);
        rasterizerData->z = z;

        ry_triPixData(renderer, rasterizerData, x, y, a, b, c, v1, v2, v3, rgba1, rgba2, rgba3);
    }
}

// rasterize triangle pixel (with depth)
void ry_triPixColorDepthData(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
    const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    const mfloat_t z = ry_lerpDepth(a, b, c, v1, v2, v3);

    // depth buffer check
    mint_t index = x + y * renderer->width;
    if (z > renderer->depthbuffer[index]) {
        renderer->depthbuffer[index] = z;

        struct ryRendererRasterizerData *rasterizerData = ry_getRasterizerData(renderer, index);
        rasterizerData->z = z;

        ry_triPixData(renderer, rasterizerData, x, y, a, b, c, v1, v2, v3, rgba1, rgba2, rgba3);
    }
}

void ry_triPixLerpData(const struct ryRenderer *const renderer, struct ryRendererRasterizerData *rasterizerData, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
    const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    ry_perspectiveWeights(&a, &b, &c, v1, v2, v3);

    mfloat_t   red = a * rgba1[0] + b * rgba2[0] + c * rgba3[0];
    mfloat_t green = a * rgba1[1] + b * rgba2[1] + c * rgba3[1];
    mfloat_t  blue = a * rgba1[2] + b * rgba2[2] + c * rgba3[2];
    mfloat_t alpha = a * rgba1[3] + b * rgba2[3] + c * rgba3[3];

    rasterizerData->r = red;
    rasterizerData->g = green;
    rasterizerData->b = blue;
    rasterizerData->a = alpha;
}

void ry_triPixLerpColorData(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
    const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    mint_t index = x + y * renderer->width;
    struct ryRendererRasterizerData *rasterizerData = ry_getRasterizerData(renderer, index);
    rasterizerData->z = ry_lerpDepth(a, b, c, v1, v2, v3);

    ry_perspectiveWeights(&a, &b, &c, v1, v2, v3);

    mfloat_t   red = a * rgba1[0] + b * rgba2[0] + c * rgba3[0];
    mfloat_t green = a * rgba1[1] + b * rgba2[1] + c * rgba3[1];
    mfloat_t  blue = a * rgba1[2] + b * rgba2[2] + c * rgba3[2];
    mfloat_t alpha = a * rgba1[3] + b * rgba2[3] + c * rgba3[3];

    rasterizerData->r = red;
    rasterizerData->g = green;
    rasterizerData->b = blue;
    rasterizerData->a = alpha;
}

// rasterize triangle (lerp; depth test; no depth write)
void ry_triPixLerpColorDepthTestData(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
    const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    const mfloat_t z = ry_lerpDepth(a, b, c, v1, v2, v3);

    mint_t index = x + y * renderer->width;
    if (z > renderer->depthbuffer[index]) {
        struct ryRendererRasterizerData *rasterizerData = ry_getRasterizerData(renderer, index);
        rasterizerData->z = z;

        ry_triPixLerpData(renderer, rasterizerData, x, y, a, b, c, v1, v2, v3, rgba1, rgba2, rgba3);
    }
}

// rasterize triangle pixel (lerp with depth)
void ry_triPixLerpColorDepthData(const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c,
    const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    const mfloat_t z = ry_lerpDepth(a, b, c, v1, v2, v3);

    // depth buffer check
    mint_t index = x + y * renderer->width;
    if (z > renderer->depthbuffer[index]) {
        renderer->depthbuffer[index] = z;

        struct ryRendererRasterizerData *rasterizerData = ry_getRasterizerData(renderer, index);
        rasterizerData->z = z;

        ry_triPixLerpData(renderer, rasterizerData, x, y, a, b, c, v1, v2, v3, rgba1, rgba2, rgba3);
    }
}

// barycentric interpolation
mint_t ry_lerpEdges(mint_t *a, mint_t *b, mint_t *c) { 
  return (c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0]); 
}

// with pre-computed values
mint_t ry_lerpEdges2(mint_t *a, mint_t *b, mint_t *c, mint_t ba1, mint_t ba2) { 
  return (c[0] - a[0]) * ba2 - (c[1] - a[1]) * ba1; 
}

int isTopLeft(mfloat_t *a, mfloat_t *b) {
    return (a[1] == b[1] && a[0] > b[0]) || (a[1] < b[1]);
}

// floating point rasterizer
void ry_rasterizeTriangle(const struct ryRenderer *const renderer,
    mfloat_t *const v1, mfloat_t *const v2, mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    // raster space conversion of the vertices
    mfloat_t p1[2], p2[2], p3[2];

    p1[0] = (v1[0] + 1) * RY_MPRECISE(0.5) * (mfloat_t)renderer->width;
    p1[1] = (v1[1] + 1) * RY_MPRECISE(0.5) * (mfloat_t)renderer->height;
    p2[0] = (v2[0] + 1) * RY_MPRECISE(0.5) * (mfloat_t)renderer->width;
    p2[1] = (v2[1] + 1) * RY_MPRECISE(0.5) * (mfloat_t)renderer->height;
    p3[0] = (v3[0] + 1) * RY_MPRECISE(0.5) * (mfloat_t)renderer->width;
    p3[1] = (v3[1] + 1) * RY_MPRECISE(0.5) * (mfloat_t)renderer->height;

    // bounding box; the bounds are the pixels whose center falls within the triangle extent
	mint_t maxX = min((mint_t)renderer->width - 1, (mint_t)(max(p1[0], max(p2[0], p3[0])) - RY_MPRECISE(0.5)));
	mint_t minX = max(0, (mint_t)MCEIL(min(p1[0], min(p2[0], p3[0])) - RY_MPRECISE(0.5)));
	mint_t maxY = min((mint_t)renderer->height - 1, (mint_t)(max(p1[1], max(p2[1], p3[1])) - RY_MPRECISE(0.5)));
	mint_t minY = max(0, (mint_t)MCEIL(min(p1[1], min(p2[1], p3[1])) - RY_MPRECISE(0.5)));

    mfloat_t dx12, dx23, dx31;
    mfloat_t dy12, dy23, dy31;

    // same winding convention as ry_lerpEdges
    mfloat_t area = (p3[0] - p1[0]) * (p2[1] - p1[1]) - (p3[1] - p1[1]) * (p2[0] - p1[0]);
    if (area > 0) {
        dx12 = p3[0] - p2[0];
        dx23 = p1[0] - p3[0];
        dx31 = p2[0] - p1[0];

        dy12 = p3[1] - p2[1];
        dy23 = p1[1] - p3[1];
        dy31 = p2[1] - p1[1];
    } else if (area < 0) {
        dx12 = p2[0] - p3[0];
        dx23 = p3[0] - p1[0];
        dx31 = p1[0] - p2[0];

        dy12 = p2[1] - p3[1];
        dy23 = p3[1] - p1[1];
        dy31 = p1[1] - p2[1];
    } else if (area == 0) {
        // degen
        return;
    } 

    // fill rule follow the winding used for the edge functions
    mfloat_t bias0, bias1, bias2;
    if (area < 0) {
        area = -area;
        bias0 = isTopLeft(v3, v2) ? 0 : nextafterf(0, INFINITY);
        bias1 = isTopLeft(v1, v3) ? 0 : nextafterf(0, INFINITY);
        bias2 = isTopLeft(v2, v1) ? 0 : nextafterf(0, INFINITY);
    } else {
        bias0 = isTopLeft(v2, v3) ? 0 : nextafterf(0, INFINITY);
        bias1 = isTopLeft(v3, v1) ? 0 : nextafterf(0, INFINITY);
        bias2 = isTopLeft(v1, v2) ? 0 : nextafterf(0, INFINITY);
    }

    const mfloat_t inv_area = RY_MPRECISE(1.) / area;

    for (mint_t y = minY; y <= maxY; y += 1) {
        const mfloat_t py = (mfloat_t)y + RY_MPRECISE(0.5);
	    for (mint_t x = minX; x <= maxX; x += 1) {
            const mfloat_t px = (mfloat_t)x + RY_MPRECISE(0.5);
			mfloat_t a = (px - p2[0]) * dy12 - (py - p2[1]) * dx12;
			mfloat_t b = (px - p3[0]) * dy23 - (py - p3[1]) * dx23;
			mfloat_t c = (px - p1[0]) * dy31 - (py - p1[1]) * dx31;

			if (a >= bias0 && b >= bias1 && c >= bias2) { // in ?
                renderer->triangle_pixel(renderer, x, y, a * inv_area, b * inv_area, c * inv_area, v1, v2, v3, rgba1, rgba2, rgba3);
			}
		}
	}
}

// plot the (shaded) triangle vertices as single pixels through the current pixel writer
void ry_rasterizePoints(const struct ryRenderer *const renderer,
    mfloat_t *const v1, mfloat_t *const v2, mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    mfloat_t *const v[3] = { v1, v2, v3 };
    const mfloat_t *const rgba[3] = { rgba1, rgba2, rgba3 };

    for (mint_t i = 0; i < 3; i += 1) {
        const mint_t x = MROUND((v[i][0] + 1) * RY_MPRECISE(0.5) * (mfloat_t)renderer->width);
        const mint_t y = MROUND((v[i][1] + 1) * RY_MPRECISE(0.5) * (mfloat_t)renderer->height);

        if (x < 0 || y < 0 || x >= (mint_t)renderer->width || y >= (mint_t)renderer->height) {
            continue;
        }

        // full weight on the plotted vertex so depth / color interpolate to it
        renderer->triangle_pixel(renderer, x, y, 1, 0, 0, v[i], v[i], v[i], rgba[i], rgba[i], rgba[i]);
    }
}

#define RY_FXONE RY_MPRECISE(256.0)
#define RY_FBITS 8
#define RY_FCEIL 0xFF

// fixed point 24.8 rasterizer (hybrid)
// more: http://acta.uni-obuda.hu/Mileff_Nehez_Dudra_63.pdf
// short explanation & code: https://web.archive.org/web/20120212184251/http://devmaster.net/forums/topic/1145-advanced-rasterization/
// this was converted from 28.4 to 24.8 fixed point to accomodate high subdivision, added interpolation of colors, z and fixed for area < 0
void ry_rasterizeTriangleFixed(const struct ryRenderer *const renderer,
    mfloat_t *const v1, mfloat_t *const v2, mfloat_t *const v3,
    const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3) {
    // raster space conversion of the vertices
    mint_t p1[2], p2[2], p3[2];
    p1[0] = MROUND((v1[0] + RY_MPRECISE(1.)) * RY_MPRECISE(0.5) *  (mfloat_t)renderer->width * RY_FXONE);
    p1[1] = MROUND((v1[1] + RY_MPRECISE(1.)) * RY_MPRECISE(0.5) * (mfloat_t)renderer->height * RY_FXONE);
    p2[0] = MROUND((v2[0] + RY_MPRECISE(1.)) * RY_MPRECISE(0.5) *  (mfloat_t)renderer->width * RY_FXONE);
    p2[1] = MROUND((v2[1] + RY_MPRECISE(1.)) * RY_MPRECISE(0.5) * (mfloat_t)renderer->height * RY_FXONE);
    p3[0] = MROUND((v3[0] + RY_MPRECISE(1.)) * RY_MPRECISE(0.5) *  (mfloat_t)renderer->width * RY_FXONE);
    p3[1] = MROUND((v3[1] + RY_MPRECISE(1.)) * RY_MPRECISE(0.5) * (mfloat_t)renderer->height * RY_FXONE);

    // edgeInterp optimization
    mint_t dx12, dx23, dx31;
    mint_t dy12, dy23, dy31;

    mfloat_t area = ry_lerpEdges(p1, p2, p3) >> RY_FBITS;
    if (area > 0) {
        dx12 = p2[0] - p3[0];
        dx23 = p3[0] - p1[0];
        dx31 = p1[0] - p2[0];

        dy12 = p2[1] - p3[1];
        dy23 = p3[1] - p1[1];
        dy31 = p1[1] - p2[1];
    } else if (area < 0) {
        // flip sign
        area = -area;
        dx12 = p3[0] - p2[0];
        dx23 = p1[0] - p3[0];
        dx31 = p2[0] - p1[0];

        dy12 = p3[1] - p2[1];
        dy23 = p1[1] - p3[1];
        dy31 = p2[1] - p1[1];
    } else if (area == 0) {
        // degen
        return;
    }

    // clipping and bounding box (&F is equivalent to ceil function)
	const mint_t maxX = min((max(p1[0], max(p2[0], p3[0])) + RY_FCEIL) >> RY_FBITS, renderer->width - 1);
	const mint_t minX = max((min(p1[0], min(p2[0], p3[0])) + RY_FCEIL) >> RY_FBITS, 0);
	const mint_t maxY = min((max(p1[1], max(p2[1], p3[1])) + RY_FCEIL) >> RY_FBITS, renderer->height - 1);
	const mint_t minY = max((min(p1[1], min(p2[1], p3[1])) + RY_FCEIL) >> RY_FBITS, 0);

    const mint_t fdx12 = dx12 << RY_FBITS;
    const mint_t fdx23 = dx23 << RY_FBITS;
    const mint_t fdx31 = dx31 << RY_FBITS;

    const mint_t fdy12 = dy12 << RY_FBITS;
    const mint_t fdy23 = dy23 << RY_FBITS;
    const mint_t fdy31 = dy31 << RY_FBITS;

    mint_t C1 = dy12 * p2[0] - dx12 * p2[1];
    mint_t C2 = dy23 * p3[0] - dx23 * p3[1];
    mint_t C3 = dy31 * p1[0] - dx31 * p1[1];

    if (dy12 < 0 || (dy12 == 0 && dx12 > 0)) C1++;
    if (dy23 < 0 || (dy23 == 0 && dx23 > 0)) C2++;
    if (dy31 < 0 || (dy31 == 0 && dx31 > 0)) C3++;

    mint_t Cy1 = C1 + dx12 * (minY << RY_FBITS) - dy12 * (minX << RY_FBITS);
    mint_t Cy2 = C2 + dx23 * (minY << RY_FBITS) - dy23 * (minX << RY_FBITS);
    mint_t Cy3 = C3 + dx31 * (minY << RY_FBITS) - dy31 * (minX << RY_FBITS);
    //

    for (mint_t y = minY; y < maxY; y += 1) {
        mint_t Cx1 = Cy1;
        mint_t Cx2 = Cy2;
        mint_t Cx3 = Cy3;
        for (mint_t x = minX; x < maxX; x += 1) {
            if ((Cx1 | Cx2 | Cx3) > 0) { // in ?
                mfloat_t a = (mfloat_t)Cx1 / RY_FXONE / area;
                mfloat_t b = (mfloat_t)Cx2 / RY_FXONE / area;
                mfloat_t c = (mfloat_t)Cx3 / RY_FXONE / area;

                renderer->triangle_pixel(renderer, x, y, a, b, c, v1, v2, v3, rgba1, rgba2, rgba3);
            }
            Cx1 -= fdy12;
            Cx2 -= fdy23;
            Cx3 -= fdy31;
        }

        Cy1 += fdx12;
        Cy2 += fdx23;
        Cy3 += fdx31;
	}
}
