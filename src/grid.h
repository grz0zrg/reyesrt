#ifndef RY_GRID_H
#define RY_GRID_H

    #include "common.h"

    enum RY_GRID_TYPE {
        RY_GRID_STATIC = 0x01,
        RY_GRID_DYNAMIC = 0x02
    };

    struct ryGrid {
        mfloat_t *vertices;
        unsigned int vertices_len;
        mfloat_t *uvs;
        unsigned int uvs_len;

        // "shading rate"
        mfloat_t step_u;
        mfloat_t step_v;

        // screen-space adaptive dicing (realtime grids); target micropolygon edge length in pixels, <= 0 disable
        mfloat_t shading_rate;
        // adaptive dicing cap (max dice count per axis)
        mint_t max_dice;

        mint_t start_u;
        mint_t start_v;
        mint_t divisor_u;
        mint_t divisor_v;

        enum RY_GRID_TYPE type;

        // geometry evaluation
        void (*eval_geom)(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv);

        // user data
        void *user_data;
    };

    extern struct ryGrid *ry_newGrid(mfloat_t step_u, mfloat_t step_v, enum RY_GRID_TYPE type);
    extern void ry_delGrid(struct ryGrid *grid);

    // diag_edge tell which triangle edge is the quad diagonal (0 = v1-v2, 1 = v1-v3, 2 = v2-v3); used by the quad wireframe modes
    extern void ry_computeGridEx(struct ryGrid *grid, mint_t su, mint_t sv, mint_t du, mint_t dv,
        void *renderer, void *camera, void *shader,
        void (*renderTriangle)(
            void *renderer, void *camera, void *shader,
            mfloat_t *v1, mfloat_t *v2, mfloat_t *v3,
            mfloat_t *t1, mfloat_t *t2, mfloat_t *t3,
            mint_t diag_edge));
    extern void ry_computeGrid(struct ryGrid *grid, mint_t su, mint_t sv, mint_t du, mint_t dv);

#endif