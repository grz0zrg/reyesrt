#include "common.h"

#include "3dmath.h"

inline void ry_perspectiveDivide(mfloat_t *p) {
    p[0] /= p[3];
    p[1] /= p[3];
    p[2] /= p[3];
}

inline void ry_computeVertexNormal(mfloat_t *result, mfloat_t *v1, mfloat_t *v2, mfloat_t *v3) {
    vec3 va; vec3 vb;

    glm_vec3_sub(v2, v1, va);
    glm_vec3_sub(v3, v1, vb);

    glm_vec3_cross(va, vb, result);
}

// AABB bounding box
inline void ry_computeVertexBox3(vec3 box[2], mfloat_t *v0, mfloat_t *v1, mfloat_t *v2) {
    box[0][0] = (v0[0] < v1[0]) ? ((v0[0] < v2[0]) ? v0[0] : v2[0]) : ((v1[0] < v2[0]) ? v1[0] : v2[0]);
    box[0][1] = (v0[1] < v1[1]) ? ((v0[1] < v2[1]) ? v0[1] : v2[1]) : ((v1[1] < v2[1]) ? v1[1] : v2[1]);
    box[0][2] = (v0[2] < v1[2]) ? ((v0[2] < v2[2]) ? v0[2] : v2[2]) : ((v1[2] < v2[2]) ? v1[2] : v2[2]);

    box[1][0] = (v0[0] > v1[0]) ? ((v0[0] > v2[0]) ? v0[0] : v2[0]) : ((v1[0] > v2[0]) ? v1[0] : v2[0]);
    box[1][1] = (v0[1] > v1[1]) ? ((v0[1] > v2[1]) ? v0[1] : v2[1]) : ((v1[1] > v2[1]) ? v1[1] : v2[1]);
    box[1][2] = (v0[2] > v1[2]) ? ((v0[2] > v2[2]) ? v0[2] : v2[2]) : ((v1[2] > v2[2]) ? v1[2] : v2[2]);
}

// matrix (perspective projection with reversed-Z: near -> 1, far -> 0)
inline void ry_makePerspective(float left, float right, float bottom, float top, float near, float far, mat4 dest) {
    glm_mat4_zero(dest);

    mfloat_t x = 2 * near / (right - left);
    mfloat_t y = 2 * near / (top - bottom);

    mfloat_t a = (right + left) / (right - left);
    mfloat_t b = (top + bottom) / (top - bottom);

    mfloat_t c = near / (far - near);
    mfloat_t d = (far * near) / (far - near);

    dest[0][0] = x;
    dest[1][1] = y;
    dest[2][0] = a;
    dest[2][1] = b;
    dest[2][2] = c;
    dest[2][3] =-1.0f;
    dest[3][2] = d;
}