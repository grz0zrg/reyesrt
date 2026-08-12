#include <math.h>
#include "cglm/cglm.h"

#include "common.h"

void ry_planePoint(mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    p[0] = nu * 2 - 1;
    p[1] = 0;
    p[2] = nv * 2 - 1;
    p[3] = 1;
}

void ry_spherePoint(mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    mfloat_t va = M_PI * (nv * 2 - 1) / 2;
    mfloat_t ua = (nu * M_PI * 2);

    p[0] = sin(ua) * cos(va);
    p[1] = sin(va);
    p[2] = cos(ua) * cos(va);
    p[3] = 1;
}

void ry_cylinderPoint(mfloat_t *p, mfloat_t nu, mfloat_t nv, mfloat_t nr, mfloat_t h) {
    mfloat_t ua = 2 * M_PI * nu;

    p[0] = sin(ua) * nr;
    p[1] = (1 - nv) * h;
    p[2] = cos(ua) * nr;
    p[3] = 1;
}

void ry_torusPoint(mfloat_t *p, mfloat_t nu, mfloat_t nv, mfloat_t radius, mfloat_t tube) {
    mfloat_t ua = nu * M_PI * 2;
    mfloat_t va = nv * M_PI * 2;
    mfloat_t m = radius + cos(va) * tube;

    p[0] = sin(ua) * m;
    p[1] = sin(va) * tube;
    p[2] = cos(ua) * m;
    p[3] = 1;
}

// apex at nv = 0, base of radius nr at nv = 1 (same axis / height convention as the cylinder)
void ry_conePoint(mfloat_t *p, mfloat_t nu, mfloat_t nv, mfloat_t nr, mfloat_t h) {
    mfloat_t ua = 2 * M_PI * nu;

    p[0] = sin(ua) * nr * nv;
    p[1] = (1 - nv) * h;
    p[2] = cos(ua) * nr * nv;
    p[3] = 1;
}

// one-sided; render with a DOUBLE sided shader
void ry_mobiusPoint(mfloat_t *p, mfloat_t nu, mfloat_t nv, mfloat_t radius, mfloat_t width) {
    mfloat_t ua = nu * M_PI * 2;
    mfloat_t t = (nv - 0.5) * width;
    mfloat_t m = radius + cos(ua * 0.5) * t;

    p[0] = sin(ua) * m;
    p[1] = sin(ua * 0.5) * t;
    p[2] = cos(ua) * m;
    p[3] = 1;
}

// signed power; keep the superellipsoid quadrant symmetry
mfloat_t ry_sgnPow(mfloat_t x, mfloat_t m) {
    mfloat_t a = pow(fabs(x), m);
    return x < 0 ? -a : a;
}

// e1 / e2 = 1 is a sphere, < 1 goes boxy, > 1 goes pinched (cushions, stars, octahedra...)
void ry_superellipsoidPoint(mfloat_t *p, mfloat_t nu, mfloat_t nv, mfloat_t e1, mfloat_t e2) {
    mfloat_t va = M_PI * (nv * 2 - 1) / 2;
    mfloat_t ua = nu * M_PI * 2;

    p[0] = ry_sgnPow(cos(va), e1) * ry_sgnPow(sin(ua), e2);
    p[1] = ry_sgnPow(sin(va), e1);
    p[2] = ry_sgnPow(cos(va), e1) * ry_sgnPow(cos(ua), e2);
    p[3] = 1;
}

// bezier patch: https://github.com/sdao/hugo-reyes
/*
    // here is an example of a random bspline surface
    mfloat_t c[][3] = { { fbg_randf(-0.5, 0), fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0)  },
        { fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0)  },
        { fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0)  },
        { fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0)  },
        { fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0)  },
        { fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0)  },
        { fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0)  },
        { fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0)  },
        { fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0)  },
        { fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0)  },
        { fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0)  },
        { fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0)  },
        { fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0)  },
        { fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0)  },
        { fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0)  },
        { fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0) , fbg_randf(-0.5, 0)  } };
*/
mfloat_t b_3_0(mfloat_t u) {
    return pow(1 - u, 3.0);
}

mfloat_t b_3_1(mfloat_t u) {
    return (3.0 * u * pow(1 - u, 2.0));
}

mfloat_t b_3_2(mfloat_t u) {
    return (3.0 * pow(u, 2.0) * (1-u));
}

mfloat_t b_3_3(mfloat_t u) {
    return pow(u, 3.0);
}

mfloat_t deriv_b_3_0(mfloat_t u) {
    return (-3.0 * pow(1 - u, 2.0));
}

mfloat_t deriv_b_3_1(mfloat_t u) {
    return (3.0 * pow(1 - u, 2.0) - 6.0 * (1 - u) * u);
}

mfloat_t deriv_b_3_2(mfloat_t u) {
    return (6.0 * (1 - u) * u - 3.0 * pow(u, 2.0));
}

mfloat_t deriv_b_3_3(mfloat_t u) {
    return (3.0 * pow(u, 2.0));
}

int ry_bezierPathIndex(int i, int j) {
    return i * 4 + j;
}

void ry_bezierPatchPoint(mfloat_t *p, mfloat_t c[][3], mfloat_t nu, mfloat_t nv) {
    vec3 r1;  vec3 r2;  vec3 r3;
    vec3 r4;  vec3 r5;  vec3 r6;
    vec3 r7;  vec3 r8;  vec3 r9;
    vec3 r10; vec3 r11; vec3 r12;
    vec3 r13; vec3 r14; vec3 r15;
    vec3 r16;

    glm_vec3_scale(c[ry_bezierPathIndex(0, 0)], (b_3_0(nu) * b_3_0(nv)), r1);
    glm_vec3_scale(c[ry_bezierPathIndex(0, 1)], (b_3_0(nu) * b_3_1(nv)), r2);
    glm_vec3_scale(c[ry_bezierPathIndex(0, 2)], (b_3_0(nu) * b_3_2(nv)), r3);
    glm_vec3_scale(c[ry_bezierPathIndex(0, 3)], (b_3_0(nu) * b_3_3(nv)), r4);
    glm_vec3_scale(c[ry_bezierPathIndex(1, 0)], (b_3_1(nu) * b_3_0(nv)), r5);
    glm_vec3_scale(c[ry_bezierPathIndex(1, 1)], (b_3_1(nu) * b_3_1(nv)), r6);
    glm_vec3_scale(c[ry_bezierPathIndex(1, 2)], (b_3_1(nu) * b_3_2(nv)), r7);
    glm_vec3_scale(c[ry_bezierPathIndex(1, 3)], (b_3_1(nu) * b_3_3(nv)), r8);
    glm_vec3_scale(c[ry_bezierPathIndex(2, 0)], (b_3_2(nu) * b_3_0(nv)), r9);
    glm_vec3_scale(c[ry_bezierPathIndex(2, 1)], (b_3_2(nu) * b_3_1(nv)), r10);
    glm_vec3_scale(c[ry_bezierPathIndex(2, 2)], (b_3_2(nu) * b_3_2(nv)), r11);
    glm_vec3_scale(c[ry_bezierPathIndex(2, 3)], (b_3_2(nu) * b_3_3(nv)), r12);
    glm_vec3_scale(c[ry_bezierPathIndex(3, 0)], (b_3_3(nu) * b_3_0(nv)), r13);
    glm_vec3_scale(c[ry_bezierPathIndex(3, 1)], (b_3_3(nu) * b_3_1(nv)), r14);
    glm_vec3_scale(c[ry_bezierPathIndex(3, 2)], (b_3_3(nu) * b_3_2(nv)), r15);
    glm_vec3_scale(c[ry_bezierPathIndex(3, 3)], (b_3_3(nu) * b_3_3(nv)), r16);

    vec3 r;

    glm_vec3_add(r1, r2, r);
    glm_vec3_add(r, r3, r);
    glm_vec3_add(r, r4, r);
    glm_vec3_add(r, r5, r);
    glm_vec3_add(r, r6, r);
    glm_vec3_add(r, r7, r);
    glm_vec3_add(r, r8, r);
    glm_vec3_add(r, r9, r);
    glm_vec3_add(r, r10, r);
    glm_vec3_add(r, r11, r);
    glm_vec3_add(r, r12, r);
    glm_vec3_add(r, r13, r);
    glm_vec3_add(r, r14, r);
    glm_vec3_add(r, r15, r);
    glm_vec3_add(r, r16, r);

    glm_vec3_copy(r, p);
    p[3] = 1;
}

void ry_bezierPatchEval(void *user_data, mfloat_t *p, mfloat_t nu, mfloat_t nv) {
    ry_bezierPatchPoint(p, (mfloat_t (*)[3])user_data, nu, nv);
}