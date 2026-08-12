#ifndef RY_SHADER_H
#define RY_SHADER_H

    #include "camera.h"

    /** 
     * @brief triangle surface visibility
     */
    enum CullFace {
        DOUBLE, ///< FRONT + BACK
        FRONT, ///< only the front facing surfaces will be visible
        BACK ///< only the back facing surfaces will be visible
    };

    /** 
     * @brief triangle surface aspect
     **/
    enum RenderMode {
        ALL, /**< FILL + WIREFRAME */
        FILL, /**< fill surface */
        WIREFRAME, /**< only draw triangle edges */
        WIREFRAME_SIDE1,
        WIREFRAME_SIDE2,
        POINTS /**< only plot the shaded vertices (point cloud) */
    };

    /** 
     * @brief triangle surface shading type
     **/
    enum Shading {
        FLAT, ///< single color surface
        SMOOTH ///< interpolated colors surface (interpolated from the 3 vertices color attribute)
    };

    /**
     * @brief triangle surface blend mode
     */
    enum BlendMode {
        NORMAL,      /**< src + (1 - src.a) * dst */
        ADDITIVE,    /**< src + dst */
        SUBTRACTIVE, /**< (1 - src) * dst */
        MULTIPLY     /**< src * dst */
    };

    /** 
     * @brief shade parameters passed to the eval func for each vertices before rendering
     **/
    struct ryShaderParams {
        mfloat_t *position;
        mfloat_t *vertice_normal;
        mfloat_t *face_normal;
        mfloat_t *color;
        vec2 uv;
        void *renderer;
    };

    /** 
     * @brief a shader; describe how a triangle surface will be rendered (material)
     **/
    struct ryShader {
        void (*eval)(mfloat_t *rgba_output, struct ryShader *shader, struct ryCamera *camera, struct ryShaderParams *params); /**< a function which output a color; will be evaluated per triangle vertice */

        enum CullFace side; /**< triangle surface visibility */
        enum RenderMode mode; /**< triangle surface aspect */
        enum BlendMode blend; /**< how the surface composites; A-buffer path */

        enum Shading shading; /**< triangle surface shading type */

        int depth_test; /**< wether depth buffer check is enabled (also disable depth write) */
        int depth_write; /**< wether depth write is enabled */
        int transparent; /**< wether the surface is transparent */
        mfloat_t alpha_test; /**< alpha value to be used when running an alpha test */

        void *user_data; /**< any custom data which must be made available to the eval function */
    };

    extern struct ryShader *ry_newShader(void (*eval)(mfloat_t *rgba_output, struct ryShader *shader, struct ryCamera *camera, struct ryShaderParams *params));
    extern void ry_delShader(struct ryShader *shader);

#endif