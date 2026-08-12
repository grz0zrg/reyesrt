/**
 * REYES core.
 */
#include <string.h>

#include "rasterizer.h"
#include "renderer.h"
#include "3dmath.h"
#include "line.h"

struct ryRenderer *ry_newRenderer(unsigned int width, unsigned int height, enum RY_RENDERER_OPTIONS options) {
    struct ryRenderer *renderer = (struct ryRenderer *)malloc(sizeof(struct ryRenderer));

    renderer->stats = (struct ryRendererStats *)calloc(1, sizeof(struct ryRendererStats));

    renderer->renderbuffer = NULL;
    renderer->depthbuffer = NULL;
    renderer->alphabuffer = NULL;
    renderer->rasterizerbuffer = NULL;

    renderer->triangle_pixel = NULL;

    renderer->wireframe_skip_edge = -1;

    renderer->width = width;
    renderer->height = height;
    renderer->components = RY_BPP;

    if (options & RY_ENABLE_DEPTH_BUFFER) {
        renderer->depthbuffer = calloc(1, width * height * sizeof(mfloat_t));

        renderer->triangle_pixel = ry_triPixDepth;
    }
    if (options & RY_ENABLE_RENDER_BUFFER) {
        renderer->renderbuffer = calloc(1, width * height * renderer->components);
        renderer->triangle_pixel = ry_triPixColor;
        ry_clrRendererRenderBuffer(renderer);
    }
    if (options & RY_ENABLE_RASTERIZER_BUFFER) {
        renderer->rasterizerbuffer = (struct ryRendererRasterizerData **)malloc(width * height * sizeof(struct ryRendererRasterizerData *));
        for (int i = 0; i < renderer->width * renderer->height; i += 1) {
            renderer->rasterizerbuffer[i] = NULL;
        }
    }

    if ((options & RY_ENABLE_DEPTH_BUFFER) && (options & RY_ENABLE_RENDER_BUFFER)) {
        renderer->triangle_pixel = ry_triPixColorDepth;
    }

    renderer->backcolor[0] = renderer->backcolor[1] = renderer->backcolor[2] = 0;
    renderer->alpha = 1;
    ry_setRendererGammaFactor(renderer, 2.2);

#if RY_BPP == 4
    renderer->alphabuffer = (mfloat_t *)malloc(width * height * sizeof(mfloat_t));
    ry_clrRendererAlphaBuffer(renderer);
#endif

    renderer->options = options;

    return renderer;
}

void ry_setRendererGammaFactor(struct ryRenderer *renderer, mfloat_t factor) {
    renderer->gamma = factor;
    renderer->gammaReciprocal = 1.0 / renderer->gamma;

    for (int i = 0; i < 256; i += 1) {
#ifdef RY_GAMMA_CORRECTED
        renderer->srgbToLinear[i] = RY_MPOW((mfloat_t)i / 255, renderer->gamma);
#else
        renderer->srgbToLinear[i] = (mfloat_t)i / 255;
#endif
    }
}

void ry_clrRendererRasterizerBuffer(struct ryRenderer *renderer) {
    if (renderer->rasterizerbuffer) {
        for (int i = 0; i < renderer->width * renderer->height; i += 1) {
            struct ryRendererRasterizerData *data = renderer->rasterizerbuffer[i];
            while (data != NULL) {
                struct ryRendererRasterizerData *tmp = data;
                data = data->next;
                free(tmp);
            }

            renderer->rasterizerbuffer[i] = NULL;
        }
    }
}

void ry_delRendererRasterizerBuffer(struct ryRenderer *renderer) {
    ry_clrRendererRasterizerBuffer(renderer);
    free(renderer->rasterizerbuffer);
}

void ry_updRendererBuffer(struct ryRenderer *renderer, unsigned int width, unsigned int height) {
    mfloat_t *depthbuffer = renderer->depthbuffer;
    if (depthbuffer) {
        renderer->depthbuffer = NULL;
        free(depthbuffer);
        renderer->depthbuffer = calloc(1, width * height * sizeof(mfloat_t));
    }

    struct ryRendererRasterizerData **rasterizerbuffer = renderer->rasterizerbuffer;
    if (rasterizerbuffer) {
        ry_delRendererRasterizerBuffer(renderer);
        renderer->rasterizerbuffer = (struct ryRendererRasterizerData **)malloc(width * height * sizeof(struct ryRendererRasterizerData *));
        for (int i = 0; i < width * height; i += 1) {
            renderer->rasterizerbuffer[i] = NULL;
        }
    }

    renderer->width = width;
    renderer->height = height;

    unsigned char *renderbuffer = renderer->renderbuffer;
    if (renderbuffer) {
        renderer->renderbuffer = NULL;
        free(renderbuffer);
        renderer->renderbuffer = (unsigned char *)malloc(width * height * renderer->components);
        ry_clrRendererRenderBuffer(renderer);
    }

    mfloat_t *alphabuffer = renderer->alphabuffer;
    if (alphabuffer) {
        renderer->alphabuffer = NULL;
        free(alphabuffer);
        renderer->alphabuffer = (mfloat_t *)malloc(width * height * sizeof(mfloat_t));
        ry_clrRendererAlphaBuffer(renderer);
    }
}

void ry_clrRendererStats(struct ryRenderer *renderer) {
    renderer->stats->tri_count = 0;
    renderer->stats->cull_count = 0;
    renderer->stats->clip_count = 0;
    renderer->stats->skip_count = 0;
}

void ry_clrRendererBuffer(struct ryRenderer *renderer) {
    ry_clrRendererDepthBuffer(renderer);
    ry_clrRendererRenderBuffer(renderer);
    ry_clrRendererAlphaBuffer(renderer);
}

void ry_clrRendererDepthBuffer(struct ryRenderer *renderer) {
    if (renderer->depthbuffer) {
        memset(renderer->depthbuffer, 0, renderer->width * renderer->height * sizeof(mfloat_t));
    }
}

void ry_clrRendererRenderBuffer(struct ryRenderer *renderer) {
    if (renderer->renderbuffer) {
        for (int i = 0; i < renderer->width * renderer->height * renderer->components; i += renderer->components) {
            renderer->renderbuffer[i + 0] = renderer->backcolor[0];
            renderer->renderbuffer[i + 1] = renderer->backcolor[1];
            renderer->renderbuffer[i + 2] = renderer->backcolor[2];
        }
    }
}

void ry_clrRendererAlphaBuffer(struct ryRenderer *renderer) {
    if (renderer->alphabuffer) {
        for (int i = 0; i < renderer->width * renderer->height; i += 1) {
            renderer->alphabuffer[i] = renderer->alpha;
        }
    }
}

void ry_delRenderer(struct ryRenderer *renderer) {
    free(renderer->renderbuffer);
    free(renderer->alphabuffer);
    free(renderer->depthbuffer);
    ry_delRendererRasterizerBuffer(renderer);
    free(renderer->stats);
    free(renderer);
}

// cull triangle against view frustrum
int ry_verticesViewCull3(struct ryCamera *camera, mfloat_t *v1, mfloat_t *v2, mfloat_t *v3) {
    if (!glm_aabb_point(camera->viewBox, v1) &&
        !glm_aabb_point(camera->viewBox, v2) &&
        !glm_aabb_point(camera->viewBox, v3)) {
        return 1;
    }
    
    return 0;
}

int ry_viewCull3(struct ryCamera *camera, mfloat_t *v1, mfloat_t *v2, mfloat_t *v3) {
#ifdef RY_ACCURATE
    vec3 vBox[2];
    ry_computeVertexBox3(vBox, v1, v2, v3);
    return !glm_aabb_aabb(camera->viewBox, vBox);
#else
    return ry_verticesViewCull3(camera, v1, v2, v3);
#endif
}
//

// cull quad against view frustrum
int ry_viewCull4(struct ryCamera *camera, mfloat_t *v1, mfloat_t *v2, mfloat_t *v3, mfloat_t *v4) {
    if (!glm_aabb_point(camera->viewBox, v1) &&
        !glm_aabb_point(camera->viewBox, v2) &&
        !glm_aabb_point(camera->viewBox, v3) && 
        !glm_aabb_point(camera->viewBox, v4)) {
        return 1;
    }
    return 0;
}

// render a triangle (extended: view frustrum clipping + culling)
void ry_triangle(struct ryRenderer *renderer, struct ryCamera *camera, struct ryShader *shader,
    mfloat_t *tv1, mfloat_t *tv2, mfloat_t *tv3,
    mfloat_t *nv1, mfloat_t *nv2, mfloat_t *nv3,
    mfloat_t *uv1, mfloat_t *uv2, mfloat_t *uv3,
    mfloat_t *cv1, mfloat_t *cv2, mfloat_t *cv3) {
    // consume the quad diagonal hint (set by the quad / grid emitters)
    const mint_t diag_edge = renderer->wireframe_skip_edge;
    renderer->wireframe_skip_edge = -1;

    vec4 v1, v2, v3;

    glm_vec4_copy(tv1, v1);
    glm_vec4_copy(tv2, v2);
    glm_vec4_copy(tv3, v3);

    // near plane guard
    if (v1[3] < RY_MPRECISE(0.000001) || v2[3] < RY_MPRECISE(0.000001) || v3[3] < RY_MPRECISE(0.000001)) {
        renderer->stats->clip_count += 1;

        return;
    }

    // perspective divide; normalized device coordinates
    ry_perspectiveDivide(v1);
    ry_perspectiveDivide(v2);
    ry_perspectiveDivide(v3);

    renderer->stats->tri_count += 1;

    // clip / cull
    if (shader->mode == ALL || shader->mode == WIREFRAME) {
        if (ry_verticesViewCull3(camera, &v1[0], &v2[0], &v3[0])) {
            renderer->stats->clip_count += 1;

            return;
        }
    } else {
        if (ry_viewCull3(camera, &v1[0], &v2[0], &v3[0])) {
            renderer->stats->clip_count += 1;

            return;
        }
    }

    vec3 normal;
    
    // normalized shade result
    vec4 rgba1, rgba2, rgba3;

    // get vertex normal (CCW; counter clock-wise order)
    ry_computeVertexNormal(normal, v1, v3, v2);

    // faces culling
    if (shader->side == FRONT) {
        if (normal[2] <= 0) { renderer->stats->cull_count += 1; return; }
    } else if (shader->side == BACK) {
        if (normal[2] > 0) { renderer->stats->cull_count += 1; return; }
    }

    // shade
    struct ryShaderParams params;
    params.renderer = (void *)renderer;
    if (shader->shading == SMOOTH) {
        params.position = v1;
        params.vertice_normal = nv1;
        params.face_normal = normal;
        params.color = cv1;
        params.uv[0] = uv1[0];
        params.uv[1] = uv1[1];
        shader->eval(rgba1, shader, camera, &params);
        params.position = v2;
        params.vertice_normal = nv2;
        params.color = cv2;
        params.uv[0] = uv2[0];
        params.uv[1] = uv2[1];
        shader->eval(rgba2, shader, camera, &params);
        params.position = v3;
        params.vertice_normal = nv3;
        params.color = cv3;
        params.uv[0] = uv3[0];
        params.uv[1] = uv3[1];
        shader->eval(rgba3, shader, camera, &params);
        // discard when alpha <= alpha_test
        if (rgba1[3] <= shader->alpha_test && rgba2[3] <= shader->alpha_test && rgba3[3] <= shader->alpha_test) {
            return;
        }
    } else {
        params.position = v1;
        params.vertice_normal = nv1;
        params.face_normal = normal;
        params.color = cv1;
        params.uv[0] = uv1[0];
        params.uv[1] = uv1[1];
        shader->eval(rgba1, shader, camera, &params);
        // discard when alpha <= alpha_test
        if (rgba1[3] <= shader->alpha_test) {
            return;
        }
    }

    // render mode
    if (shader->mode == FILL || shader->mode == ALL || shader->mode == POINTS) {
        const int transparent = (shader->transparent || shader->blend != NORMAL) && renderer->rasterizerbuffer;

        if (renderer->depthbuffer && shader->depth_test) {
            if (shader->depth_write) {
                if (shader->shading == SMOOTH) {
                    renderer->triangle_pixel = transparent ? ry_triPixLerpColorDepthData : ry_triPixLerpColorDepth;
                } else {
                    renderer->triangle_pixel = transparent ? ry_triPixColorDepthData : ry_triPixColorDepth;
                }
            } else {
                if (shader->shading == SMOOTH) {
                    renderer->triangle_pixel = transparent ? ry_triPixLerpColorDepthTestData : ry_triPixLerpColorDepthTest;
                } else {
                    renderer->triangle_pixel = transparent ? ry_triPixColorDepthTestData : ry_triPixColorDepthTest;
                }
            }
        } else {
            if (shader->shading == SMOOTH) {
                renderer->triangle_pixel = transparent ? ry_triPixLerpColorData : ry_triPixLerpColor;
            } else {
                renderer->triangle_pixel = transparent ? ry_triPixColorData : ry_triPixColor;
            }
        }

        renderer->blend = (unsigned char)shader->blend;

        if (shader->mode == POINTS) {
            if (shader->shading == SMOOTH) {
                ry_rasterizePoints(renderer, v1, v2, v3, rgba1, rgba2, rgba3);
            } else {
                // FLAT only shade rgba1
                ry_rasterizePoints(renderer, v1, v2, v3, rgba1, rgba1, rgba1);
            }
        } else {
        #ifdef RY_FIXED
            ry_rasterizeTriangleFixed(renderer, v1, v2, v3, rgba1, rgba2, rgba3);
        #else
            ry_rasterizeTriangle(renderer, v1, v2, v3, rgba1, rgba2, rgba3);
        #endif
        }
    }

    if (shader->mode == WIREFRAME ||
        shader->mode == WIREFRAME_SIDE1 ||
        shader->mode == WIREFRAME_SIDE2 ||
        shader->mode == ALL) {
        // raster space
        mfloat_t x1 = (v1[0] + 1) * 0.5 * (mfloat_t)renderer->width;
        mfloat_t y1 = (v1[1] + 1) * 0.5 * (mfloat_t)renderer->height;
        mfloat_t x2 = (v2[0] + 1) * 0.5 * (mfloat_t)renderer->width;
        mfloat_t y2 = (v2[1] + 1) * 0.5 * (mfloat_t)renderer->height;
        mfloat_t x3 = (v3[0] + 1) * 0.5 * (mfloat_t)renderer->width;
        mfloat_t y3 = (v3[1] + 1) * 0.5 * (mfloat_t)renderer->height;

        mfloat_t cx1 = 0, cy1 = 0, cx2 = 0, cy2 = 0, ct0 = 0, ct1 = 1;

        // edges are depth tested against surfaces (with a bias so they don't fight, see ry_line)
        const int wire_depth_test = renderer->depthbuffer && shader->depth_test;
        const int wire_depth_write = renderer->depthbuffer && shader->depth_write;

        // the quad wireframe modes skip the quad diagonal given by the emitter,
        // WIREFRAME_SIDE1 / WIREFRAME_SIDE2 fall back to a fixed edge for plain triangles (meshes)
        mint_t skip_edge = -1;
        if (shader->mode == WIREFRAME_SIDE1 || shader->mode == WIREFRAME_SIDE2) {
            skip_edge = diag_edge;
            if (skip_edge < 0) {
                skip_edge = (shader->mode == WIREFRAME_SIDE1) ? 1 : 0;
            }
        }

        if (skip_edge != 0) {
            if (ry_lineClip(0, renderer->width - 1, 0, renderer->height - 1, x1, y1, x2, y2, &cx1, &cy1, &cx2, &cy2, &ct0, &ct1)) {
                ry_line(renderer, cx1, cy1, cx2, cy2,
                    v1[2] + (v2[2] - v1[2]) * ct0, v1[2] + (v2[2] - v1[2]) * ct1,
                    rgba1[0], rgba1[1], rgba1[2], wire_depth_test, wire_depth_write);
            }
        }

        if (skip_edge != 1) {
            if (ry_lineClip(0, renderer->width - 1, 0, renderer->height - 1, x1, y1, x3, y3, &cx1, &cy1, &cx2, &cy2, &ct0, &ct1)) {
                ry_line(renderer, cx1, cy1, cx2, cy2,
                    v1[2] + (v3[2] - v1[2]) * ct0, v1[2] + (v3[2] - v1[2]) * ct1,
                    rgba1[0], rgba1[1], rgba1[2], wire_depth_test, wire_depth_write);
            }
        }

        if (skip_edge != 2) {
            if (ry_lineClip(0, renderer->width - 1, 0, renderer->height - 1, x2, y2, x3, y3, &cx1, &cy1, &cx2, &cy2, &ct0, &ct1)) {
                ry_line(renderer, cx1, cy1, cx2, cy2,
                    v2[2] + (v3[2] - v2[2]) * ct0, v2[2] + (v3[2] - v2[2]) * ct1,
                    rgba1[0], rgba1[1], rgba1[2], wire_depth_test, wire_depth_write);
            }
        }
    }
}

// render a quad (note: a quad is two triangles, extended: view frustrum clipping + culling)
void ry_quad(struct ryRenderer *renderer, struct ryCamera *camera, struct ryShader *shader,
    mfloat_t *v1, mfloat_t *v2, mfloat_t *v3, mfloat_t *v4,
    mfloat_t *uv1, mfloat_t *uv2, mfloat_t *uv3, mfloat_t *uv4) {
    // view frustrum culling
    if (shader->mode > 1) { // wireframe only
        if (ry_viewCull4(camera, &v1[0], &v2[0], &v3[0], &v4[0])) {
            renderer->stats->clip_count += 1;

            return;
        }
    }

    renderer->wireframe_skip_edge = 1; // quad diagonal is v1-v3
    ry_triangle(renderer, camera, shader, v1, v2, v3, NULL, NULL, NULL, uv1, uv2, uv3, NULL, NULL, NULL);
    renderer->wireframe_skip_edge = 0; // quad diagonal is v1-v2
    ry_triangle(renderer, camera, shader, v1, v3, v4, NULL, NULL, NULL, uv1, uv3, uv4, NULL, NULL, NULL);
}

// render grid triangle (to be passed to grid function)
void ry_gridTriangle(void *renderer, void *camera, void *shader,
    mfloat_t *v1, mfloat_t *v2, mfloat_t *v3,
    mfloat_t *t1, mfloat_t *t2, mfloat_t *t3,
    mint_t diag_edge) {
    vec4 vc1, vc2, vc3;

    struct ryRenderer *r = (struct ryRenderer *)renderer;
    glm_mat4_mulv(r->mvp, v1, vc1);
    glm_mat4_mulv(r->mvp, v2, vc2);
    glm_mat4_mulv(r->mvp, v3, vc3);
    r->wireframe_skip_edge = diag_edge;
    ry_triangle(r, (struct ryCamera *)camera, (struct ryShader *)shader, vc1, vc2, vc3, NULL, NULL, NULL, t1, t2, t3, NULL, NULL, NULL);
}

// screen-space adaptive dicing / LOD: estimate the projected stretch of a grid by sampling
// eval_geom on a coarse lattice then derive the dice rate so micropolygon edges
// land near shading_rate pixels (bound / dice heuristic without the split stage)
#define RY_DICE_LATTICE 9
void ry_adaptGridDice(struct ryRenderer *renderer, struct ryGrid *grid) {
    vec2 s[RY_DICE_LATTICE][RY_DICE_LATTICE];

    for (int j = 0; j < RY_DICE_LATTICE; j += 1) {
        for (int i = 0; i < RY_DICE_LATTICE; i += 1) {
            vec4 p;
            grid->eval_geom(grid->user_data, p,
                (mfloat_t)i / (RY_DICE_LATTICE - 1),
                (mfloat_t)j / (RY_DICE_LATTICE - 1));
            glm_mat4_mulv(renderer->mvp, p, p);

            if (p[3] < RY_MPRECISE(0.000001)) {
                return;
            }

            // raster space
            s[j][i][0] = (p[0] / p[3] + 1) * RY_MPRECISE(0.5) * (mfloat_t)renderer->width;
            s[j][i][1] = (p[1] / p[3] + 1) * RY_MPRECISE(0.5) * (mfloat_t)renderer->height;
        }
    }

    mfloat_t len_u = 0, len_v = 0;
    for (int j = 0; j < RY_DICE_LATTICE; j += 1) {
        for (int i = 1; i < RY_DICE_LATTICE; i += 1) {
            len_u = MFMAX(len_u, glm_vec2_distance(s[j][i - 1], s[j][i]));
            len_v = MFMAX(len_v, glm_vec2_distance(s[i - 1][j], s[i][j]));
        }
    }

    len_u *= (RY_DICE_LATTICE - 1);
    len_v *= (RY_DICE_LATTICE - 1);

    mint_t nu = (mint_t)MROUND(len_u / grid->shading_rate);
    mint_t nv = (mint_t)MROUND(len_v / grid->shading_rate);
    nu = min(max(nu, 1), grid->max_dice);
    nv = min(max(nv, 1), grid->max_dice);
    nu = (nu + grid->divisor_u - 1) / grid->divisor_u * grid->divisor_u;
    nv = (nv + grid->divisor_v - 1) / grid->divisor_v * grid->divisor_v;

    grid->step_u = RY_MPRECISE(1.) / (mfloat_t)nu;
    grid->step_v = RY_MPRECISE(1.) / (mfloat_t)nv;
}

// render a micropolygons patch from static data (mesh) or from grid compute function (dynamic; direct)
void ry_grid(struct ryRenderer *renderer, struct ryCamera *camera, struct ryObject *obj) {
    if (!obj->shader) {
        return;
    }

    struct ryGrid *grid = obj->grid;

    if (grid->type == RY_GRID_STATIC) {
        if (!grid->vertices_len || !grid->uvs_len) {
            return;
        }

        int i, ui = 0;
        for (i = 0; i < grid->vertices_len; i += 3) {
            vec4 v1, v2, v3;
            vec2 u1, u2, u3;

            v1[0] = grid->vertices[i * 4 + 0];
            v1[1] = grid->vertices[i * 4 + 1];
            v1[2] = grid->vertices[i * 4 + 2];
            v1[3] = grid->vertices[i * 4 + 3];

            v2[0] = grid->vertices[i * 4 + 4];
            v2[1] = grid->vertices[i * 4 + 5];
            v2[2] = grid->vertices[i * 4 + 6];
            v2[3] = grid->vertices[i * 4 + 7];

            v3[0] = grid->vertices[i * 4 + 8];
            v3[1] = grid->vertices[i * 4 + 9];
            v3[2] = grid->vertices[i * 4 + 10];
            v3[3] = grid->vertices[i * 4 + 11];

            glm_mat4_mulv(renderer->mvp, v1, v1);
            glm_mat4_mulv(renderer->mvp, v2, v2);
            glm_mat4_mulv(renderer->mvp, v3, v3);

            u1[0] = grid->uvs[ui++];
            u1[1] = grid->uvs[ui++];

            u2[0] = grid->uvs[ui++];
            u2[1] = grid->uvs[ui++];

            u3[0] = grid->uvs[ui++];
            u3[1] = grid->uvs[ui++];

            // triangles are stored in pairs; quad diagonal is v1-v3, second is v1-v2
            renderer->wireframe_skip_edge = ((i / 3) & 1) ? 0 : 1;
            ry_triangle(renderer, camera, obj->shader, v1, v2, v3, NULL, NULL, NULL, u1, u2, u3, NULL, NULL, NULL);
        }
    } else if (grid->type == RY_GRID_DYNAMIC) {
        if (grid->shading_rate > 0 && grid->eval_geom) {
            ry_adaptGridDice(renderer, grid);
        }

        ry_computeGridEx(grid, grid->start_u, grid->start_v, grid->divisor_u, grid->divisor_v, renderer, camera, obj->shader, ry_gridTriangle);
    }
}

// render a mesh (must have vertices, normals, uvs and colors data)
void ry_mesh(struct ryRenderer *renderer, struct ryCamera *camera, struct ryObject *obj) {
    struct ryMesh *mesh = obj->mesh;

    if (!mesh->vertices_len || !mesh->indices_len || !mesh->normals_len || !mesh->uvs_len || !mesh->colors_len) {
        return;
    }
    
    vec4 v1, v2, v3;
    vec2 u1, u2, u3;
    vec3 c1, c2, c3;
    vec3 n1, n2, n3;

    int i;
    for (i = 0; i + 2 < mesh->indices_len; i += 3) {
        const unsigned int idx[3] = {
            mesh->indices[i + 0],
            mesh->indices[i + 1],
            mesh->indices[i + 2]
        };

        mfloat_t *const vp[3] = { v1, v2, v3 };
        mfloat_t *const np[3] = { n1, n2, n3 };
        mfloat_t *const up[3] = { u1, u2, u3 };
        mfloat_t *const cp[3] = { c1, c2, c3 };

        for (int k = 0; k < 3; k += 1) {
            const unsigned int vi = idx[k];

            vp[k][0] = mesh->vertices[vi * 3 + 0];
            vp[k][1] = mesh->vertices[vi * 3 + 1];
            vp[k][2] = mesh->vertices[vi * 3 + 2];
            vp[k][3] = 1;

            np[k][0] = mesh->normals[vi * 3 + 0];
            np[k][1] = mesh->normals[vi * 3 + 1];
            np[k][2] = mesh->normals[vi * 3 + 2];

            cp[k][0] = mesh->colors[vi * 3 + 0];
            cp[k][1] = mesh->colors[vi * 3 + 1];
            cp[k][2] = mesh->colors[vi * 3 + 2];

            up[k][0] = mesh->uvs[vi * 2 + 0];
            up[k][1] = mesh->uvs[vi * 2 + 1];
        }

        glm_mat4_mulv(renderer->mvp, v1, v1);
        glm_mat4_mulv(renderer->mvp, v2, v2);
        glm_mat4_mulv(renderer->mvp, v3, v3);

        ry_triangle(renderer, camera, obj->shader, v1, v2, v3, n1, n2, n3, u1, u2, u3, c1, c2, c3);
    }
}

// render scene node (recursive)
void ry_renderInternal(struct ryRenderer *renderer, struct ryCamera *camera, struct rySceneNode *sn) {
    if (!sn->visible) {
        return;
    }

    if (sn->objects) {
        for (int i = 0; i < sn->object_count; i += 1) {
            struct ryObject *object = sn->objects[i];

            if (object && object->visible) {
                // compute model view projection matrix
                mat4 model;
                glm_mat4_identity(model);
                glm_mat4_mul(camera->projection, camera->view, renderer->mvp);
                glm_mat4_mul(sn->world, object->model, &model[0]);
                glm_mat4_mul(renderer->mvp, &model[0], renderer->mvp);

                if (object->grid) {
                    ry_grid(renderer, camera, object);
                } else if (object->mesh) {
                    ry_mesh(renderer, camera, object);
                }
            }
        }
    }

    for (int i = 0; i < sn->children_index; i += 1) {
        struct rySceneNode *children = sn->children[i];
        if (children) {
            ry_renderInternal(renderer, camera, children);
        }
    }
}

// compose final frame from renderer output data
void ry_compose(struct ryRenderer *renderer) {
    if (!renderer->rasterizerbuffer) {
        return;
    }

    unsigned char *renderbuffer = renderer->renderbuffer;

    for (int i = 0; i < renderer->width * renderer->height; i += 1) {
        struct ryRendererRasterizerData *fragment = renderer->rasterizerbuffer[i];
        if (!fragment) {
            continue;
        }

        fragment = ry_rasterizerDataDepthSort(fragment);
        renderer->rasterizerbuffer[i] = fragment;

        const unsigned int index = i * renderer->components;
        const int ri = index + 0, gi = index + 1, bi = index + 2;

        mfloat_t r = renderer->srgbToLinear[renderbuffer[ri]];
        mfloat_t g = renderer->srgbToLinear[renderbuffer[gi]];
        mfloat_t b = renderer->srgbToLinear[renderbuffer[bi]];
        mfloat_t a = renderer->alphabuffer ? renderer->alphabuffer[i] : 1;

        mfloat_t znear = 0;

        while (fragment != NULL) {
            switch (fragment->blend) {
                default:
                case NORMAL: {
                    const mfloat_t ia = 1 - fragment->a;
                    r = fragment->r + ia * r;
                    g = fragment->g + ia * g;
                    b = fragment->b + ia * b;
                    a = fragment->a + ia * a;
                } break;

                case ADDITIVE:
                    r += fragment->r;
                    g += fragment->g;
                    b += fragment->b;
                    a += fragment->a;
                    break;

                case SUBTRACTIVE:
                    r = MFMAX(0, r - fragment->r);
                    g = MFMAX(0, g - fragment->g);
                    b = MFMAX(0, b - fragment->b);
                    a = fragment->a + (1 - fragment->a) * a;
                    break;

                case MULTIPLY:
                    r *= fragment->r;
                    g *= fragment->g;
                    b *= fragment->b;
                    a *= fragment->a;
                    break;
            }

            if (fragment->z > znear) {
                znear = fragment->z;
            }

            fragment = fragment->next;
        }

        if (renderer->alphabuffer) {
            renderer->alphabuffer[i] = a;
        }

        if (renderer->depthbuffer && znear > renderer->depthbuffer[i]) {
            renderer->depthbuffer[i] = znear;
        }

#ifdef RY_GAMMA_CORRECTED
        renderbuffer[ri] = min(RY_MPOW(r, renderer->gammaReciprocal) * 255, 255);
        renderbuffer[gi] = min(RY_MPOW(g, renderer->gammaReciprocal) * 255, 255);
        renderbuffer[bi] = min(RY_MPOW(b, renderer->gammaReciprocal) * 255, 255);
#else
        renderbuffer[ri] = min(r * 255, 255);
        renderbuffer[gi] = min(g * 255, 255);
        renderbuffer[bi] = min(b * 255, 255);
#endif
    }
}

// render a scene node
void ry_render(struct ryRenderer *renderer, struct ryCamera *camera, struct rySceneNode *sn) {
    ry_clrRendererRasterizerBuffer(renderer);

    ry_renderInternal(renderer, camera, sn);

    ry_compose(renderer);
}
