#ifndef RY_RASTERIZER_DATA_H
#define RY_RASTERIZER_DATA_H

    #include "common.h"

    /** 
     * @brief rasterizer data (for A-buffer / transparent objects or deferred rendering)
     */
    struct ryRendererRasterizerData {
        mfloat_t r, g, b, a;
        mfloat_t z;

        unsigned char blend;

        struct ryRendererRasterizerData *next;
    };

    extern struct ryRendererRasterizerData *ry_rasterizerDataDepthSort(struct ryRendererRasterizerData *node);

#endif