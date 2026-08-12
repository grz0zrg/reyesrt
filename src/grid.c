#include <stdlib.h>
#include <string.h>

#include "cglm/cglm.h"

#include "common.h"

#include "grid.h"

struct ryGrid *ry_newGrid(mfloat_t step_u, mfloat_t step_v, enum RY_GRID_TYPE type) {
    struct ryGrid *grid = (struct ryGrid *)calloc(1, sizeof(struct ryGrid));

    grid->step_u = step_u;
    grid->step_v = step_v;
    grid->type = type;
    grid->user_data = NULL;

    grid->shading_rate = 0;
    grid->max_dice = 256;

    grid->vertices = NULL;
    grid->vertices_len = 0;
    grid->uvs = NULL;
    grid->uvs_len = 0;

    grid->eval_geom = NULL;

    grid->start_u = 0;
    grid->start_v = 0;
    grid->divisor_u = 1;
    grid->divisor_v = 1;

    return grid;
}

void ry_delGridGeometry(struct ryGrid *grid) {
    if (grid->vertices) {
        free(grid->vertices);
        grid->vertices = NULL;
        grid->vertices_len = 0;
    }

    if (grid->uvs) {
        free(grid->uvs);
        grid->uvs = NULL;
        grid->uvs_len = 0;
    }
}

void ry_delGrid(struct ryGrid *grid) {
    ry_delGridGeometry(grid);

    free(grid);
}

/**
 * Compute a grid geometry, either generate a mesh (vertices and uvs) in STATIC mode or
 * the grid is computed / rendered dynamically by passing the triangle rasterization function.
 *
 * In STATIC mode the grid can be computed again dynamically in RAM (without realloc) by calling the function again UNLESS any grid params (step,su,sv,du,dv) change.
 * 
 * @param grid 
 * @param su start u (which part of the grid to start from; useful for parallelism)
 * @param sv start v
 * @param du divisor u (how much to divide the grid, will be used to compute the length of a grid part; useful for parallelism)
 * @param dv divisor v
 * @param renderer passed to the renderTriangle function (context propagation)
 * @param camera passed to the renderTriangle function (context propagation)
 * @param shader passed to the renderTriangle function (context propagation)
 * @param renderTriangle function which take render context + vertice data and render a triangle from it
 */
void ry_computeGridEx(struct ryGrid *grid, mint_t su, mint_t sv, mint_t du, mint_t dv,
    void *renderer, void *camera, void *shader,
    void (*renderTriangle)(
        void *renderer, void *camera, void *shader,
        mfloat_t *v1, mfloat_t *v2, mfloat_t *v3,
        mfloat_t *t1, mfloat_t *t2, mfloat_t *t3,
        mint_t diag_edge)) {
    // uv
    vec2 uv1;
    vec2 uv2;
    vec2 uv3;

    // currently evaluated point
    vec4 p;

    // the extent of the grid this renderer will render (parallelism feature)
    long int total_size_u = 1.0 / grid->step_u;
    long int total_size_v = 1.0 / grid->step_v;
    long int size_u = total_size_u / du;
    long int size_v = total_size_v / dv;

    long int start_u = su * size_u;
    long int start_u1 = start_u + 1;

    long int start_v = sv * size_v;
    long int start_v1 = start_v + 1;

    mfloat_t first_u = (mfloat_t)start_u / (mfloat_t)total_size_u;
    mfloat_t first_v = (mfloat_t)start_v / (mfloat_t)total_size_v;

    // one grid cell in normalized UV space
    mfloat_t cell_u = RY_MPRECISE(1.) / (mfloat_t)total_size_u;
    mfloat_t cell_v = RY_MPRECISE(1.) / (mfloat_t)total_size_v;
    //

    // grid construction setup
    // the algorithm remember a whole line vertices in order to construct the quad (out of two triangles)
    vec4 upl = { 0 }; // upper left vertice
    // this will store a single row of vertices (upper) so we can build quads / triangles iteratively later on
    mfloat_t up[size_u * 4 + 4];

    long int step_v = 1;
    long int step_u = 1;

    if (grid->type == RY_GRID_STATIC) {
        // 2 triangles (6 vertices) per grid cell
        unsigned int len = size_u * size_v * 6;
        if (grid->vertices_len != len || grid->uvs_len != len) {
            ry_delGridGeometry(grid);
        }

        grid->vertices_len = len;
        if (!grid->vertices) {
            grid->vertices = (mfloat_t *)malloc(sizeof(mfloat_t) * grid->vertices_len * 4);
        }

        grid->uvs_len = len;
        if (!grid->uvs) {
            grid->uvs = (mfloat_t *)malloc(sizeof(mfloat_t) * grid->uvs_len * 2);
        }
    }

    // evaluate whole line for first column
    long int u = 0; long int v = 0;
    for (u = start_u; u <= start_u + size_u; u += step_u) {
        mfloat_t nu = (mfloat_t)u / (mfloat_t)total_size_u;

        if (grid->eval_geom) {
            grid->eval_geom(grid->user_data, p, nu, first_v);
        }

        // project; clip space
//        glm_mat4_mulv(renderer->mvp, p, p);

        long int ui = (u - start_u) * 4;
        
        glm_vec4_copy(&up[ui], upl);
        glm_vec4_copy(p, &up[ui]);
    }

    // vertices
    vec4 v1; vec4 v2; vec4 v3; vec4 v4;
    unsigned long int vi = 0, ni = 0;

    for (v = start_v1; v <= start_v + size_v; v += step_v) {
        mfloat_t nv = (mfloat_t)v / (mfloat_t)total_size_v;

        // evaluate u first
        if (grid->eval_geom) {
            grid->eval_geom(grid->user_data, p, first_u, nv);
        }

        // project; clip space
//        glm_mat4_mulv(renderer->mvp, p, p);

        glm_vec4_copy(&up[0], upl);
        glm_vec4_copy(p, &up[0]);

        for (u = start_u1; u <= start_u + size_u; u += step_u) {
            long int ui = (u - start_u) * 4;

            mfloat_t nu = (mfloat_t)u / (mfloat_t)total_size_u;

            if (grid->eval_geom) {
                grid->eval_geom(grid->user_data, p, nu, nv);
            }

            // project; clip space
//            glm_mat4_mulv(renderer->mvp, p, p);

            // first triangle vertices
            // **** v2
            //  * *
            //   **
            //    * v3
            glm_vec4_copy(upl, v1);  // current - 1 (upper point)
            glm_vec4_copy(&up[ui], v2); // upper point 
            glm_vec4_copy(p, v3); // current

            // second triangle vertice
            // computed here because wireframe use it (so we draw quads instead of triangles)
            // **** v2
            // * *
            // **
            // * v4
            glm_vec4_copy(&up[ui - 4], v4);
            //

            uv1[0] = nu - cell_u; uv1[1] = nv - cell_v;
            uv2[0] = nu; uv2[1] = nv - cell_v;
            uv3[0] = nu; uv3[1] = nv;

            if (grid->type == RY_GRID_STATIC) {
                grid->vertices[vi++] = v1[0]; grid->vertices[vi++] = v1[1]; grid->vertices[vi++] = v1[2]; grid->vertices[vi++] = v1[3];
                grid->vertices[vi++] = v2[0]; grid->vertices[vi++] = v2[1]; grid->vertices[vi++] = v2[2]; grid->vertices[vi++] = v2[3];
                grid->vertices[vi++] = v3[0]; grid->vertices[vi++] = v3[1]; grid->vertices[vi++] = v3[2]; grid->vertices[vi++] = v3[3];

                grid->uvs[ni++] = uv1[0]; grid->uvs[ni++] = uv1[1];
                grid->uvs[ni++] = uv2[0]; grid->uvs[ni++] = uv2[1];
                grid->uvs[ni++] = uv3[0]; grid->uvs[ni++] = uv3[1];
            } else if (grid->type == RY_GRID_DYNAMIC) {
                renderTriangle(renderer, camera, shader, v1, v2, v3, uv1, uv2, uv3, 1);
            }

        // second triangle
            uv2[0] = nu - cell_u; uv2[1] = nv;

            if (grid->type == RY_GRID_STATIC) {
                grid->vertices[vi++] = v1[0]; grid->vertices[vi++] = v1[1]; grid->vertices[vi++] = v1[2]; grid->vertices[vi++] = v1[3];
                grid->vertices[vi++] = v3[0]; grid->vertices[vi++] = v3[1]; grid->vertices[vi++] = v3[2]; grid->vertices[vi++] = v3[3];
                grid->vertices[vi++] = v4[0]; grid->vertices[vi++] = v4[1]; grid->vertices[vi++] = v4[2]; grid->vertices[vi++] = v4[3];

                grid->uvs[ni++] = uv1[0]; grid->uvs[ni++] = uv1[1];
                grid->uvs[ni++] = uv3[0]; grid->uvs[ni++] = uv3[1];
                grid->uvs[ni++] = uv2[0]; grid->uvs[ni++] = uv2[1];
            } else if (grid->type == RY_GRID_DYNAMIC) {
                renderTriangle(renderer, camera, shader, v1, v3, v4, uv1, uv3, uv2, 0);
            }

        // skip render
            // store overwritten vertice (upper left)
            glm_vec4_copy(&up[ui], upl);
            // accumulate line vertices
            glm_vec4_copy(p, &up[ui]);
        }
    }
}

/**
 * Compute a grid geometry, see ry_computeGridEx
 * 
 * @param grid 
 * @param su start u (which part of the grid to start from; useful for parallelism)
 * @param sv start v
 * @param du divisor u (how much to divide the grid, will be used to compute the length of a grid part; useful for parallelism)
 * @param dv divisor v
 */
void ry_computeGrid(struct ryGrid *grid, mint_t su, mint_t sv, mint_t du, mint_t dv) {
    ry_computeGridEx(grid, su, sv, du, dv, NULL, NULL, NULL, NULL);
}
