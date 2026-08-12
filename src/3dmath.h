#ifndef RY_3DMATH_H
#define RY_3DMATH_H

    #include "cglm/cglm.h"
    #include "common.h"

    // AABB bounding box
    extern void ry_computeVertexBox3(vec3 box[2], mfloat_t *v0, mfloat_t *v1, mfloat_t *v2);

    extern void ry_perspectiveDivide(mfloat_t *p);
    extern void ry_computeVertexNormal(mfloat_t *result, mfloat_t *v1, mfloat_t *v2, mfloat_t *v3);

    extern void ry_makePerspective(float left, float right, float bottom, float top, float near, float far, mat4 dest);

    #define min(a,b) (((a)<(b))?(a):(b))
    #define max(a,b) (((a)>(b))?(a):(b))

#endif