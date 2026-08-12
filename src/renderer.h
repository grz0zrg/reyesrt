#ifndef RY_RENDERER_H
#define RY_RENDERER_H

    #include "rasterizer_data.h"
    #include "scenenode.h"

    /** 
     * @brief renderer options
     **/
    enum RY_RENDERER_OPTIONS {
        RY_ENABLE_RENDER_BUFFER = 0x01, /**< wether a render buffer is allocated / used */
        RY_ENABLE_DEPTH_BUFFER = 0x02, /**< wether a depth buffer is allocated / used */
        RY_ENABLE_RASTERIZER_BUFFER = 0x04 /**< wether a rasterizer buffer is allocated / used */
    };

    /** 
     * @brief render statistics
     **/
    struct ryRendererStats {
        long int tri_count; /**< number of rendered triangles */
        long int cull_count; /**< number of triangles culled */
        long int clip_count; /**< number of triangles clipped */
        long int skip_count; /**< number of objects culled */
    };

    struct ryRenderer {
        enum RY_RENDERER_OPTIONS options; /**< renderer options */

        struct ryRendererRasterizerData **rasterizerbuffer; /**< internal; rasterizer output data */
        unsigned char blend; /**< internal; blend mode of the surface being rasterized */
        mint_t wireframe_skip_edge; /**< internal; quad diagonal of the next triangle */

        unsigned char *renderbuffer; /**< render buffer data */
        mfloat_t *depthbuffer; /**< depth buffer data */
        mfloat_t *alphabuffer; /**< alpha buffer data */

        unsigned int width; /**< width (in pixels) of the render and associated buffers */
        unsigned int height; /**< height (in pixels) of the render and associated buffers */
        unsigned int components; /**< components of the render buffer (3 = RGB, 4 = RGBA) */

        unsigned char backcolor[3]; /**< render buffer clear color */
        mfloat_t alpha; /**< alpha buffer clear color */

        mfloat_t srgbToLinear[256]; /**< decode LUT */
        mfloat_t gamma; /**< gamma factor */
        mfloat_t gammaReciprocal; /** pre computed reciprocal gamma factor */

        struct ryRendererStats *stats; /**< render statistics */

        void (*triangle_pixel)(
            const struct ryRenderer *const renderer, mint_t x, mint_t y, mfloat_t a, mfloat_t b, mfloat_t c, 
            const mfloat_t *const v1, const mfloat_t *const v2, const mfloat_t *const v3,
            const mfloat_t *const rgba1, const mfloat_t *const rgba2, const mfloat_t *const rgba3); /**< triangle pixel function */

        mat4 mvp; /**< internal; model view projection matrix after a render() call */
    };

    extern struct ryRenderer *ry_newRenderer(unsigned int width, unsigned int height, enum RY_RENDERER_OPTIONS options);
    extern void ry_updRendererBuffer(struct ryRenderer *renderer, unsigned int width, unsigned int height);
    extern void ry_clrRendererStats(struct ryRenderer *renderer);
    extern void ry_clrRendererBuffer(struct ryRenderer *renderer);
    extern void ry_clrRendererDepthBuffer(struct ryRenderer *renderer);
    extern void ry_clrRendererRenderBuffer(struct ryRenderer *renderer);
    extern void ry_clrRendererAlphaBuffer(struct ryRenderer *renderer);
    extern void ry_clrRendererRasterizerBuffer(struct ryRenderer *renderer);
    extern void ry_delRenderer(struct ryRenderer * renderer);

    extern void ry_triangle(struct ryRenderer *renderer, struct ryCamera *camera, struct ryShader *shader,
        mfloat_t *tv1, mfloat_t *tv2, mfloat_t *tv3,
        mfloat_t *nv1, mfloat_t *nv2, mfloat_t *nv3,
        mfloat_t *uv1, mfloat_t *uv2, mfloat_t *uv3,
        mfloat_t *cv1, mfloat_t *cv2, mfloat_t *cv3);
    extern void ry_quad(struct ryRenderer *renderer, struct ryCamera *camera, struct ryShader *shader,
        mfloat_t *v1, mfloat_t *v2, mfloat_t *v3, mfloat_t *v4,
        mfloat_t *uv1, mfloat_t *uv2, mfloat_t *uv3, mfloat_t *uv4);
    extern void ry_grid(struct ryRenderer *renderer, struct ryCamera *camera, struct ryObject *obj);
    // set grid step from the projected grid size so micropolygon edges land near grid->shading_rate pixels
    extern void ry_adaptGridDice(struct ryRenderer *renderer, struct ryGrid *grid);
    extern void ry_render(struct ryRenderer *renderer, struct ryCamera *camera, struct rySceneNode *sn);

    extern void ry_setRendererGammaFactor(struct ryRenderer *renderer, mfloat_t factor);

#endif